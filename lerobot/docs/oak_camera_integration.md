# OAK Camera Integration for LeRobot

This document describes how to use OAK (OpenCV AI Kit) cameras with the LeRobot framework.

## What are OAK Cameras?

OAK cameras are AI-enabled stereo cameras with on-device neural network inference capabilities. They support:
- High-quality RGB capture
- Stereo depth perception
- On-device AI processing
- Multiple camera sockets (depending on model)

## Installation

Install the OAK camera dependencies:

```bash
# From the lerobot directory
pip install -e ".[oak]"

# Or install depthai directly
pip install depthai
```

## Finding Available OAK Cameras

Use the `lerobot-find-cameras` script to discover connected OAK cameras:

```bash
# Find all cameras (including OAK)
lerobot-find-cameras

# Find only OAK cameras
lerobot-find-cameras oak

# Save test images from OAK cameras
lerobot-find-cameras oak --output-dir outputs/oak_test --record-time-s 5
```

This will display information about each detected OAK camera, including:
- Device ID (MxID)
- USB speed
- Platform (RVC2, RVC3, etc.)
- Available camera sockets
- Mono and color camera capabilities

## Basic Usage

### Python API

```python
from lerobot.cameras.oak import OAKCamera, OAKCameraConfig

# Create camera configuration
config = OAKCameraConfig(
    fps=30,
    width=1920,
    height=1080,
)

# Create and connect to camera
camera = OAKCamera(config)
camera.connect()

# Capture a frame
frame = camera.read()  # Returns numpy array (height, width, 3)

# Disconnect when done
camera.disconnect()
```

### Configuration Options

```python
config = OAKCameraConfig(
    device_id="14442C10D13F5FD000",  # Optional: specific device ID
    fps=30,                           # Frames per second
    width=1920,                       # Frame width
    height=1080,                      # Frame height
    color_mode=ColorMode.RGB,         # RGB or BGR
    rotation=Cv2Rotation.NO_ROTATION, # 0°, 90°, 180°, or 270°
    enable_depth=False,               # Enable depth stream
    socket="CAM_A",                   # Camera socket (CAM_A, CAM_B, etc.)
    warmup_s=1,                       # Warmup time in seconds
    ir_laser_intensity=0.0,           # IR projector intensity (0.0-1.0)
)
```

### With Depth

```python
config = OAKCameraConfig(
    fps=30,
    width=1280,
    height=720,
    enable_depth=True,
)

camera = OAKCamera(config)
camera.connect()

# Read RGB frame
rgb_frame = camera.read()

# Read depth frame
depth_frame = camera.read_depth()  # Returns numpy array or None
```

## Usage with Robot Configurations

### In Python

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
            socket="CAM_A",
        ),
        "wrist": OAKCameraConfig(
            device_id="14442C10D13F5FD000",  # Specific device
            fps=30,
            width=1280,
            height=720,
            socket="CAM_A",
        ),
    }
)
```

### In Command Line

```bash
lerobot-teleoperate \
    --robot.type=omx_follower \
    --robot.port=/dev/ttyUSB0 \
    --robot.cameras='{"front": {"type": "oak", "fps": 30, "width": 1920, "height": 1080}}' \
    --teleop.type=omx_leader \
    --teleop.port=/dev/ttyUSB1
```

## Recording Data with OAK Cameras

```bash
lerobot-record \
    --robot.type=omx_follower \
    --robot.port=/dev/ttyUSB0 \
    --robot.cameras='{"front": {"type": "oak", "fps": 30, "width": 1920, "height": 1080, "enable_depth": false}}' \
    --teleop.type=omx_leader \
    --teleop.port=/dev/ttyUSB1 \
    --output-dir outputs/my_dataset \
    --fps 30 \
    --num-episodes 10
```

## Multiple OAK Cameras

When using multiple OAK cameras, you need to specify device IDs:

```python
cameras = {
    "front": OAKCameraConfig(
        device_id="14442C10D13F5FD000",  # First camera
        fps=30,
        width=1920,
        height=1080,
    ),
    "wrist": OAKCameraConfig(
        device_id="18443010A1E8B51200",  # Second camera
        fps=30,
        width=1280,
        height=720,
    ),
}
```

Find device IDs using `lerobot-find-cameras oak`.

## Camera Sockets

OAK devices have multiple camera sockets. Common configurations:
- **OAK-D**: `CAM_A` (RGB), `CAM_B` (left mono), `CAM_C` (right mono)
- **OAK-D Pro**: Additional `CAM_D`, `CAM_E`, `CAM_F` sockets
- **OAK-1**: Single `CAM_A` (RGB only, no depth)

Use the `socket` parameter to select which camera to use:

```python
config = OAKCameraConfig(
    socket="CAM_A",  # Use RGB camera
    # Or "CAM_B", "CAM_C", etc.
)
```

## Depth Capture

Depth requires a stereo camera pair (two mono cameras):

```python
config = OAKCameraConfig(
    fps=30,
    width=1280,
    height=720,
    enable_depth=True,  # Automatically uses available mono cameras
    socket="CAM_A",     # Depth aligned to this camera
)

camera = OAKCamera(config)
camera.connect()

rgb = camera.read()
depth = camera.read_depth()  # Depth map in millimeters
```

## Troubleshooting

### No cameras detected
```bash
# Check USB connection
lsusb | grep 03e7

# Verify depthai installation
python -c "import depthai as dai; print(dai.__version__)"

# Check for conflicting processes
sudo fuser /dev/bus/usb/*/*
```

### ImportError: No module named 'depthai'
```bash
pip install depthai
```

### USB speed warning
- OAK cameras work best with USB 3.0 or higher
- Check your USB cable and port support USB 3.x
- Some functionality may be limited on USB 2.0

### Multiple cameras not detected
- Make sure each camera has sufficient power
- Use powered USB hubs for multiple cameras
- Try different USB ports

## Performance Tips

1. **Resolution**: Lower resolutions (640x480, 1280x720) provide better FPS
2. **USB Speed**: Use USB 3.0 or higher for best performance
3. **Warmup**: Allow 1-2 seconds warmup time for stable capture
4. **Depth**: Depth computation adds overhead; disable if not needed

## Example Scripts

See `examples/oak_camera_example.py` for a complete working example.

## Supported OAK Models

This integration has been tested with:
- OAK-D
- OAK-D Lite
- OAK-D Pro
- OAK-1

Other OAK models should work but may require specific configuration.

## Further Reading

- [OAK Camera Documentation](https://docs.luxonis.com/)
- [DepthAI Python API](https://docs.luxonis.com/projects/api/en/latest/)
- [LeRobot Camera Documentation](https://huggingface.co/docs/lerobot/cameras)
