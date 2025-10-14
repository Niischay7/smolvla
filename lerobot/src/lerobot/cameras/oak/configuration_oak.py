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

from dataclasses import dataclass

from ..configs import CameraConfig, ColorMode, Cv2Rotation


@CameraConfig.register_subclass("oak")
@dataclass
class OAKCameraConfig(CameraConfig):
    """Configuration class for OAK (OpenCV AI Kit) camera devices.

    This class provides configuration options for OAK cameras accessed through
    the DepthAI library. OAK cameras are AI-enabled stereo cameras that support
    depth perception, neural network inference, and high-quality RGB capture.

    Example configurations:
    ```python
    # Basic RGB configuration
    OAKCameraConfig(fps=30, width=1920, height=1080)
    
    # Configuration with specific device ID
    OAKCameraConfig(device_id="14442C10D13F5FD000", fps=30, width=1920, height=1080)
    
    # Configuration with depth enabled
    OAKCameraConfig(fps=30, width=1920, height=1080, enable_depth=True)
    
    # Configuration with rotation
    OAKCameraConfig(fps=30, width=1280, height=720, rotation=Cv2Rotation.ROTATE_90)
    ```

    Attributes:
        device_id: Optional specific OAK device ID (MxID) to connect to. If None, connects to the first available device.
        fps: Requested frames per second for the color stream.
        width: Requested frame width in pixels for the color stream.
        height: Requested frame height in pixels for the color stream.
        color_mode: Color mode for image output (RGB or BGR). Defaults to RGB.
        rotation: Image rotation setting (0°, 90°, 180°, or 270°). Defaults to no rotation.
        enable_depth: Whether to enable depth stream. Defaults to False.
        socket: Camera socket to use (CAM_A, CAM_B, CAM_C, etc.). Defaults to CAM_A (RGB camera).
        warmup_s: Time reading frames before returning from connect (in seconds). Defaults to 1.
        ir_laser_intensity: Intensity of IR laser dot projector (0.0-1.0). Only for devices with IR projector. Defaults to 0.0 (off).

    Note:
        - OAK cameras require the depthai library to be installed: `pip install depthai`
        - Device ID can be found using `lerobot-find-cameras oak` command
        - Not all OAK devices support depth or IR projection
    """

    device_id: str | None = None
    color_mode: ColorMode = ColorMode.RGB
    rotation: Cv2Rotation = Cv2Rotation.NO_ROTATION
    enable_depth: bool = False
    socket: str = "CAM_A"
    warmup_s: int = 1
    ir_laser_intensity: float = 0.0

    def __post_init__(self):
        if self.color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"`color_mode` is expected to be {ColorMode.RGB.value} or {ColorMode.BGR.value}, but {self.color_mode} is provided."
            )

        if self.rotation not in (
            Cv2Rotation.NO_ROTATION,
            Cv2Rotation.ROTATE_90,
            Cv2Rotation.ROTATE_180,
            Cv2Rotation.ROTATE_270,
        ):
            raise ValueError(
                f"`rotation` is expected to be in {(Cv2Rotation.NO_ROTATION, Cv2Rotation.ROTATE_90, Cv2Rotation.ROTATE_180, Cv2Rotation.ROTATE_270)}, but {self.rotation} is provided."
            )

        if self.ir_laser_intensity < 0.0 or self.ir_laser_intensity > 1.0:
            raise ValueError(
                f"`ir_laser_intensity` must be between 0.0 and 1.0, but {self.ir_laser_intensity} is provided."
            )

        # Validate socket name
        valid_sockets = ["CAM_A", "CAM_B", "CAM_C", "CAM_D", "CAM_E", "CAM_F"]
        if self.socket not in valid_sockets:
            raise ValueError(
                f"`socket` must be one of {valid_sockets}, but {self.socket} is provided."
            )
