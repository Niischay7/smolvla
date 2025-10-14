#!/usr/bin/env python

"""
Example script demonstrating how to use OAK cameras with LeRobot.

This script shows:
1. How to configure an OAK camera
2. How to use it with robot configurations  
3. How to capture RGB and depth frames

Examples:

# Basic usage with default OAK camera
python examples/oak_camera_example.py

# Specific device ID
python examples/oak_camera_example.py --device-id 14442C10D13F5FD000

# With depth enabled
python examples/oak_camera_example.py --enable-depth

# Different resolution
python examples/oak_camera_example.py --width 1280 --height 720
"""

import argparse
import time

import cv2
import numpy as np

from lerobot.cameras.oak import OAKCamera, OAKCameraConfig


def main():
    parser = argparse.ArgumentParser(description="OAK Camera Example")
    parser.add_argument("--device-id", type=str, default=None, help="Specific OAK device ID (MxID)")
    parser.add_argument("--width", type=int, default=1920, help="Frame width")
    parser.add_argument("--height", type=int, default=1080, help="Frame height")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second")
    parser.add_argument("--enable-depth", action="store_true", help="Enable depth stream")
    parser.add_argument("--socket", type=str, default="CAM_A", help="Camera socket (CAM_A, CAM_B, etc.)")
    parser.add_argument("--duration", type=int, default=10, help="Duration to capture in seconds")
    args = parser.parse_args()

    # Create camera configuration
    config = OAKCameraConfig(
        device_id=args.device_id,
        fps=args.fps,
        width=args.width,
        height=args.height,
        enable_depth=args.enable_depth,
        socket=args.socket,
    )

    print(f"Creating OAK camera with config: {config}")

    # Create camera instance
    camera = OAKCamera(config)

    # Connect to camera
    print("Connecting to camera...")
    camera.connect()
    print("Camera connected successfully!")

    # Capture frames
    print(f"Capturing frames for {args.duration} seconds...")
    start_time = time.time()
    frame_count = 0

    try:
        while time.time() - start_time < args.duration:
            # Read RGB frame
            rgb_frame = camera.read()
            frame_count += 1

            # Display frame info
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                actual_fps = frame_count / elapsed
                print(f"Captured {frame_count} frames at {actual_fps:.1f} FPS")
                print(f"Frame shape: {rgb_frame.shape}, dtype: {rgb_frame.dtype}")

            # Optionally read depth frame
            if args.enable_depth:
                depth_frame = camera.read_depth()
                if depth_frame is not None and frame_count % 30 == 0:
                    print(f"Depth frame shape: {depth_frame.shape}, dtype: {depth_frame.dtype}")

            # Display the frame (press 'q' to quit early)
            cv2.imshow("OAK RGB", cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nCapture interrupted by user")

    finally:
        # Disconnect camera
        cv2.destroyAllWindows()
        camera.disconnect()
        print(f"Camera disconnected. Total frames captured: {frame_count}")


def example_with_robot():
    """
    Example showing how to use OAK camera in robot configurations.
    
    You can use OAK cameras in your robot configs like this:
    
    ```python
    from lerobot.cameras.oak import OAKCameraConfig
    from lerobot.robots.omx_follower import Omx_FollowerConfig
    
    robot_config = Omx_FollowerConfig(
        port="/dev/ttyUSB0",
        cameras={
            "front": OAKCameraConfig(
                fps=30,
                width=1920,
                height=1080,
                enable_depth=False,
                socket="CAM_A"
            ),
            "wrist": OAKCameraConfig(
                device_id="14442C10D13F5FD000",  # Specific device
                fps=30,
                width=1280,
                height=720,
            )
        }
    )
    ```
    
    Or in command line arguments:
    
    ```bash
    lerobot-teleoperate \
        --robot.type=omx_follower \
        --robot.port=/dev/ttyUSB0 \
        --robot.cameras='{"front": {"type": "oak", "fps": 30, "width": 1920, "height": 1080}}' \
        --teleop.type=omx_leader \
        --teleop.port=/dev/ttyUSB1
    ```
    """
    pass


if __name__ == "__main__":
    main()
