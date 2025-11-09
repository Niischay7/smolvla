#!/usr/bin/env python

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

"""Interactive prompt for camera exclusion in training."""

import logging
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

logger = logging.getLogger(__name__)


def prompt_for_camera_exclusion(
    repo_id: str,
    root: str | None = None,
    revision: str | None = None,
    interactive: bool = True
) -> list[str]:
    """
    Prompt user to select which cameras to exclude from training.
    
    Args:
        repo_id: Dataset repository ID
        root: Root directory for dataset
        revision: Dataset revision
        interactive: If False, returns empty list (no exclusions)
    
    Returns:
        List of camera names to exclude
    """
    if not interactive:
        return []
    
    try:
        # Load dataset metadata to get available cameras
        ds_meta = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)
        
        if not ds_meta.camera_keys:
            logger.info("No cameras found in dataset. Skipping camera exclusion prompt.")
            return []
        
        # Extract camera names from keys like "observation.images.top" -> "top"
        camera_names = []
        for key in ds_meta.camera_keys:
            if key.startswith("observation.images."):
                camera_name = key.split("observation.images.")[-1]
                camera_names.append(camera_name)
        
        if not camera_names:
            logger.info("No cameras found in dataset. Skipping camera exclusion prompt.")
            return []
        
        print("\n" + "="*60)
        print("CAMERA SELECTION FOR TRAINING")
        print("="*60)
        print(f"\nFound {len(camera_names)} camera(s) in dataset:")
        for i, cam in enumerate(camera_names, 1):
            print(f"  {i}. {cam}")
        
        print("\n" + "-"*60)
        print("Do you want to exclude any cameras from training?")
        print("(Excluded cameras will be replaced with black images)")
        print("-"*60)
        
        while True:
            response = input("\nExclude cameras? (yes/no) [no]: ").strip().lower()
            if response in ['', 'n', 'no']:
                print("\n✓ Using all cameras for training.")
                return []
            elif response in ['y', 'yes']:
                break
            else:
                print("Please enter 'yes' or 'no'.")
        
        # Get cameras to exclude
        excluded = []
        print(f"\nEnter camera names to exclude (comma-separated)")
        print(f"Available: {', '.join(camera_names)}")
        print(f"Example: wrist,side")
        
        while True:
            selection = input("\nCameras to exclude: ").strip()
            if not selection:
                print("No cameras selected. Using all cameras.")
                return []
            
            # Parse comma-separated list
            excluded = [cam.strip() for cam in selection.split(',')]
            
            # Validate camera names
            invalid = [cam for cam in excluded if cam not in camera_names]
            if invalid:
                print(f"\n❌ Invalid camera name(s): {', '.join(invalid)}")
                print(f"   Available cameras: {', '.join(camera_names)}")
                continue
            
            # Confirm selection
            print(f"\n{'='*60}")
            print(f"Cameras to be EXCLUDED (black images): {', '.join(excluded)}")
            remaining = [cam for cam in camera_names if cam not in excluded]
            print(f"Cameras to be USED for training: {', '.join(remaining)}")
            print(f"{'='*60}")
            
            confirm = input("\nConfirm? (yes/no) [yes]: ").strip().lower()
            if confirm in ['', 'y', 'yes']:
                print(f"\n✓ Training will exclude: {', '.join(excluded)}")
                return excluded
            else:
                print("\nLet's try again...")
                excluded = []
                
    except Exception as e:
        logger.warning(f"Error loading dataset metadata for camera selection: {e}")
        logger.warning("Skipping camera exclusion prompt.")
        return []
