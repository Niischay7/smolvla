# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Provides the OAKCamera class for capturing frames from OAK cameras using DepthAI.
"""

import logging
import time
from threading import Event, Lock, Thread
from typing import Any

import cv2
import numpy as np

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..camera import Camera
from ..utils import get_cv2_rotation
from .configuration_oak import ColorMode, OAKCameraConfig

logger = logging.getLogger(__name__)


class OAKCamera(Camera):
    """
    Manages OAK camera interactions using the DepthAI library.

    This class provides a high-level interface to connect to, configure, and read
    frames from OAK (OpenCV AI Kit) cameras. It supports both synchronous and
    asynchronous frame reading, with optional depth stream support.

    OAK cameras are AI-enabled stereo cameras with on-device neural network inference
    capabilities. This implementation focuses on RGB frame capture with optional depth.

    Use the provided utility script to find available OAK cameras:
    ```bash
    lerobot-find-cameras oak
    ```

    Example:
        ```python
        from lerobot.cameras.oak import OAKCamera, OAKCameraConfig
        
        # Basic usage
        config = OAKCameraConfig(fps=30, width=1920, height=1080)
        camera = OAKCamera(config)
        camera.connect()

        # Read 1 frame synchronously
        color_image = camera.read()
        print(color_image.shape)

        # Read 1 frame asynchronously
        async_image = camera.async_read()

        # When done, properly disconnect the camera
        camera.disconnect()

        # Example with depth enabled
        depth_config = OAKCameraConfig(
            fps=30,
            width=1280,
            height=720,
            enable_depth=True
        )
        depth_camera = OAKCamera(depth_config)
        # ... connect, read, disconnect ...
        ```
    """

    def __init__(self, config: OAKCameraConfig):
        """
        Initializes the OAKCamera instance.

        Args:
            config: The configuration settings for the camera.
        """
        super().__init__(config)

        self.config = config
        self.device_id = config.device_id
        self.fps = config.fps
        self.color_mode = config.color_mode
        self.warmup_s = config.warmup_s
        self.enable_depth = config.enable_depth
        self.socket = config.socket
        self.ir_laser_intensity = config.ir_laser_intensity

        # DepthAI objects
        self.device = None
        self.pipeline = None
        self.rgb_queue = None
        self.depth_queue = None

        # Async capture thread
        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock: Lock = Lock()
        self.latest_frame: np.ndarray | None = None
        self.new_frame_event: Event = Event()

        self.rotation: int | None = get_cv2_rotation(config.rotation)

        # Import depthai here to allow the module to be imported without depthai installed
        try:
            import depthai as dai
            self.dai = dai
        except ImportError:
            raise ImportError(
                "The 'depthai' library is required to use OAKCamera. "
                "Install it with: pip install depthai"
            )

    def __str__(self) -> str:
        device_str = f"device_id={self.device_id}" if self.device_id else "default"
        return f"{self.__class__.__name__}({device_str}, socket={self.socket})"

    @property
    def is_connected(self) -> bool:
        """Checks if the camera is currently connected."""
        return self.device is not None and self.pipeline is not None

    def connect(self, warmup: bool = True):
        """
        Connects to the OAK camera specified in the configuration.

        Initializes the DepthAI device and pipeline, configures camera settings,
        and starts the pipeline.

        Args:
            warmup: If True (default), captures warmup frames before returning.

        Raises:
            DeviceAlreadyConnectedError: If the camera is already connected.
            ConnectionError: If no OAK device is found or connection fails.
            RuntimeError: If pipeline creation or configuration fails.
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")

        try:
            # Connect to device
            if self.device_id:
                device_info = self.dai.DeviceInfo(self.device_id)
                self.device = self.dai.Device(device_info)
            else:
                available_devices = self.dai.Device.getAllAvailableDevices()
                if not available_devices:
                    raise ConnectionError(
                        "No OAK devices found. Run `lerobot-find-cameras oak` to find available cameras."
                    )
                self.device = self.dai.Device()

            # Set IR laser intensity if supported
            if self.ir_laser_intensity > 0.0:
                intensity_value = int(self.ir_laser_intensity * 1200)  # Scale 0.0-1.0 to 0-1200
                if not self.device.setIrLaserDotProjectorIntensity(intensity_value):
                    logger.warning(
                        f"Failed to set IR laser projector intensity to {intensity_value}. "
                        "Device may not support this feature."
                    )

            # Create pipeline with device context (DepthAI v3 style)
            self.pipeline = self.dai.Pipeline(self.device)

            # Get socket enum
            socket_enum = getattr(self.dai.CameraBoardSocket, self.socket)

            # Create camera node using builder pattern (DepthAI v3 style)
            cam_rgb = self.pipeline.create(self.dai.node.Camera).build(socket_enum)

            # Determine output resolution and frame type
            # Use 1280x720 as default for better compatibility with OAK-1/CAM_A sensors
            width = self.width if self.width else 1280
            height = self.height if self.height else 720
            
            # Fallback for unsupported resolutions
            if width == 1920 and height == 1080:
                width, height = 1280, 720
                logger.info(f"Using 1280x720 instead of 1920x1080 for better sensor compatibility")
            
            output_resolution = (width, height)
            # Use interleaved format (BGR888i/RGB888i) not planar (BGR888p/RGB888p)
            # Interleaved is the standard format expected by OpenCV
            frame_type = self.dai.ImgFrame.Type.BGR888i if self.color_mode == ColorMode.BGR else self.dai.ImgFrame.Type.RGB888i
            
            # Request output from camera with FPS
            cam_out_node = cam_rgb.requestOutput(output_resolution, frame_type, fps=self.fps or 30)
            
            # Create output queue for RGB
            self.rgb_queue = cam_out_node.createOutputQueue(maxSize=4, blocking=False)

            # Optional depth configuration
            self.has_depth = False
            self.depth_queue = None
            if self.enable_depth:
                # Find stereo camera pair
                cam_features = self.device.getConnectedCameraFeatures()
                mono_cameras = [
                    feature.socket for feature in cam_features
                    if self.dai.CameraSensorType.MONO in feature.supportedTypes
                ]

                if len(mono_cameras) >= 2:
                    # Create mono cameras using builder pattern
                    mono_left = self.pipeline.create(self.dai.node.Camera).build(mono_cameras[0])
                    mono_right = self.pipeline.create(self.dai.node.Camera).build(mono_cameras[1])

                    # Request full resolution outputs
                    left_out = mono_left.requestFullResolutionOutput(self.dai.ImgFrame.Type.GRAY8, fps=self.fps or 30)
                    right_out = mono_right.requestFullResolutionOutput(self.dai.ImgFrame.Type.GRAY8, fps=self.fps or 30)

                    # Create stereo depth node using builder pattern
                    stereo = self.pipeline.create(self.dai.node.StereoDepth).build(
                        left=left_out,
                        right=right_out,
                    )
                    stereo.setDepthAlign(socket_enum)

                    # Create output queue for depth
                    self.depth_queue = stereo.depth.createOutputQueue(maxSize=4, blocking=False)
                    self.has_depth = True
                else:
                    logger.warning(
                        f"Depth enabled but only {len(mono_cameras)} mono cameras found. "
                        "Depth stream will not be available."
                    )

            # Start pipeline
            self.pipeline.start()

            # Warmup
            if warmup:
                start_time = time.time()
                while time.time() - start_time < self.warmup_s:
                    self.read()
                    time.sleep(0.1)

            logger.info(f"{self} connected.")

        except Exception as e:
            # Cleanup on error
            if self.device:
                self.device.close()
                self.device = None
            self.pipeline = None
            raise ConnectionError(f"Failed to connect to {self}: {e}")

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """
        Detects all available OAK cameras connected to the system.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries containing information about
                                  each detected OAK camera, including device ID, USB speed,
                                  and available camera sockets.
        """
        try:
            import depthai as dai
        except ImportError:
            logger.error(
                "The 'depthai' library is required to find OAK cameras. "
                "Install it with: pip install depthai"
            )
            return []

        devices = dai.Device.getAllAvailableDevices()
        cameras = []

        for device_info in devices:
            try:
                # Create temporary device to get features
                device = dai.Device(device_info)
                cam_features = device.getConnectedCameraFeatures()
                platform = device.getPlatform()
                
                # Get device ID
                device_id = device_info.getDeviceId() if hasattr(device_info, 'getDeviceId') else device_info.deviceId
                
                # Format to match expected structure (similar to OpenCV/RealSense)
                camera_info = {
                    "type": "OAK",
                    "id": device_id,
                    "device_id": device_id,
                    "usb_speed": device_info.state.name,
                    "platform": platform.name,
                    "available_sockets": [feature.socket.name for feature in cam_features],
                    "mono_cameras": [
                        feature.socket.name for feature in cam_features
                        if dai.CameraSensorType.MONO in feature.supportedTypes
                    ],
                    "color_cameras": [
                        feature.socket.name for feature in cam_features
                        if dai.CameraSensorType.COLOR in feature.supportedTypes
                    ],
                }
                cameras.append(camera_info)
                
                # Close device
                device.close()
                
            except Exception as e:
                device_id_str = device_info.getDeviceId() if hasattr(device_info, 'getDeviceId') else str(device_info.deviceId)
                logger.warning(f"Failed to get info for device {device_id_str}: {e}")

        return cameras

    def read(self, color_mode: ColorMode | None = None) -> np.ndarray:
        """
        Capture and return a single frame from the camera.

        Args:
            color_mode: Desired color mode for the output frame. If None,
                       uses the camera's configured color mode.

        Returns:
            np.ndarray: Captured frame as a numpy array with shape (height, width, 3).

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If frame capture fails.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected. Call connect() first.")

        try:
            # Get frame from queue - use tryGet() to avoid blocking on disconnection
            img_frame = self.rgb_queue.tryGet()
            
            if img_frame is None:
                # No frame available yet, wait a bit
                import time
                time.sleep(0.001)
                img_frame = self.rgb_queue.get()  # Blocking get
            
            if img_frame is None:
                raise RuntimeError("No frame available from queue")
            
            # getCvFrame() ALWAYS returns BGR format regardless of requested format
            # (see DepthAI documentation: "converted to color BGR interleaved")
            frame = img_frame.getCvFrame()

            # Convert from BGR (getCvFrame's output) to desired color mode
            target_mode = color_mode if color_mode else self.color_mode
            if target_mode == ColorMode.RGB:
                # getCvFrame returns BGR, convert to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # If target_mode is BGR, frame is already in BGR from getCvFrame()

            # Apply rotation if configured
            if self.rotation is not None:
                frame = cv2.rotate(frame, self.rotation)

            return frame

        except Exception as e:
            raise RuntimeError(f"Failed to read frame from {self}: {e}")

    def read_depth(self) -> np.ndarray | None:
        """
        Capture and return a depth frame if depth is enabled.

        Returns:
            np.ndarray | None: Depth frame as a numpy array, or None if depth is not enabled.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected. Call connect() first.")

        if not self.has_depth or self.depth_queue is None:
            return None

        try:
            depth_frame_data = self.depth_queue.get()
            depth_frame = depth_frame_data.getFrame()
            return depth_frame
        except Exception as e:
            logger.warning(f"Failed to read depth frame from {self}: {e}")
            return None

    def async_read(self, timeout_ms: float = 200) -> np.ndarray:
        """
        Reads the latest available frame data asynchronously.

        This method retrieves the most recent frame captured by the background
        read thread. It does not block waiting for the camera hardware directly,
        but may wait up to timeout_ms for the background thread to provide a frame.

        Args:
            timeout_ms (float): Maximum time in milliseconds to wait for a frame
                to become available. Defaults to 200ms (0.2 seconds).

        Returns:
            np.ndarray: The latest captured frame.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            TimeoutError: If no frame data becomes available within the specified timeout.
            RuntimeError: If the background thread died unexpectedly.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected. Call connect() first.")

        # Start async capture thread if not running
        if self.thread is None or not self.thread.is_alive():
            self._start_capture_thread()

        # Wait for a new frame with timeout
        if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
            thread_alive = self.thread is not None and self.thread.is_alive()
            raise TimeoutError(
                f"Timed out waiting for frame from {self} after {timeout_ms} ms. "
                f"Read thread alive: {thread_alive}."
            )

        # Get the latest frame
        with self.frame_lock:
            if self.latest_frame is None:
                raise RuntimeError(
                    f"No frame available from async capture thread for {self}. "
                    "This should not happen. Please report this issue on GitHub."
                )
            self.new_frame_event.clear()  # Clear the event for next frame
            return self.latest_frame.copy()

    def _start_capture_thread(self) -> None:
        """
        Starts or restarts the background capture thread if it's not running.
        
        This method initializes the async capture thread that continuously reads
        frames from the camera in the background.
        """
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=0.1)
        if self.stop_event is not None:
            self.stop_event.set()

        self.stop_event = Event()
        self.thread = Thread(target=self._capture_loop, args=(), name=f"{self}_capture_loop")
        self.thread.daemon = True
        self.thread.start()
        logger.debug(f"Started async capture thread for {self}")

    def _capture_loop(self) -> None:
        """
        Internal method that runs in a separate thread for continuous frame capture.

        This method continuously captures frames and stores them in `latest_frame`,
        making them available for async_read() calls.
        """
        while not self.stop_event.is_set():
            try:
                frame = self.read()
                with self.frame_lock:
                    self.latest_frame = frame
                    self.new_frame_event.set()
            except Exception as e:
                logger.error(f"Error in capture loop for {self}: {e}")
                time.sleep(0.01)

    def disconnect(self) -> None:
        """
        Disconnect from the OAK camera and release all resources.

        Stops the async capture thread if running, closes the device connection,
        and cleans up all resources.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Stop async capture thread if running
        if self.thread is not None and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join(timeout=5.0)
            if self.thread.is_alive():
                logger.warning(f"Async capture thread for {self} did not stop gracefully.")

        # Stop pipeline before closing device
        if self.pipeline:
            try:
                self.pipeline.stop()
            except Exception as e:
                logger.warning(f"Error stopping pipeline: {e}")
        
        # Close device
        if self.device:
            try:
                self.device.close()
            except Exception as e:
                logger.warning(f"Error closing device: {e}")

        self.device = None
        self.pipeline = None
        self.rgb_queue = None
        self.depth_queue = None
        self.thread = None
        self.stop_event = None

        logger.info(f"{self} disconnected.")
