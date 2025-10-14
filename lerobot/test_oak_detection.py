#!/usr/bin/env python3

"""
Quick test script to verify OAK camera detection works.
"""

import sys
sys.path.insert(0, '/home/sid/BTP_OMX_Lerobot/lerobot/src')

try:
    from lerobot.cameras.oak import OAKCamera
    
    print("Testing OAK camera detection...")
    cameras = OAKCamera.find_cameras()
    
    if cameras:
        print(f"\n✅ Found {len(cameras)} OAK camera(s):")
        for i, cam in enumerate(cameras):
            print(f"\n  Camera {i + 1}:")
            for key, value in cam.items():
                print(f"    {key}: {value}")
    else:
        print("\n❌ No OAK cameras found")
        print("   - Make sure an OAK camera is connected")
        print("   - Check if depthai is installed: pip install depthai")
        print("   - Try running: lsusb | grep 03e7")
        
except ImportError as e:
    print(f"\n❌ Import error: {e}")
    print("   Make sure depthai is installed: pip install depthai")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
