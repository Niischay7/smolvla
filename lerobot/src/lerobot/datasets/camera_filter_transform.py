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

"""Transform to exclude specific cameras by replacing them with black images."""

import torch


class CameraFilterTransform:
    """
    Transform that replaces excluded camera observations with black images.
    
    This is useful when you want to train a policy on a subset of cameras while
    keeping the model architecture unchanged.
    
    Args:
        excluded_cameras: List of camera names to exclude (e.g., ["wrist", "side"])
    
    Example:
        >>> transform = CameraFilterTransform(excluded_cameras=["wrist"])
        >>> batch = {
        ...     "observation.images.top": torch.rand(1, 3, 480, 640),
        ...     "observation.images.wrist": torch.rand(1, 3, 480, 640),
        ... }
        >>> filtered_batch = transform(batch)
        >>> # filtered_batch["observation.images.wrist"] will be all zeros
    """
    
    def __init__(self, excluded_cameras: list[str] | None = None):
        self.excluded_cameras = excluded_cameras or []
    
    def __call__(self, batch: dict) -> dict:
        """
        Replace excluded camera observations with black images.
        
        Args:
            batch: Dictionary containing observation data
            
        Returns:
            Modified batch with excluded cameras replaced by black images
        """
        if not self.excluded_cameras:
            return batch
        
        for key in list(batch.keys()):
            # Check if this is a camera observation key
            if key.startswith("observation.images."):
                # Extract camera name (e.g., "observation.images.wrist" -> "wrist")
                camera_name = key.split("observation.images.")[-1]
                
                # If this camera is excluded, replace with black image
                if camera_name in self.excluded_cameras:
                    if isinstance(batch[key], torch.Tensor):
                        # Create black tensor with same shape
                        batch[key] = torch.zeros_like(batch[key])
                    else:
                        # Handle numpy array or other types
                        import numpy as np
                        if isinstance(batch[key], np.ndarray):
                            batch[key] = np.zeros_like(batch[key])
        
        return batch
    
    def __repr__(self) -> str:
        return f"CameraFilterTransform(excluded_cameras={self.excluded_cameras})"
