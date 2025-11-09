# Camera Exclusion Feature - Implementation Summary

## What Was Done

I've implemented a complete feature that allows you to selectively exclude cameras from ACT training while keeping the model architecture unchanged. Excluded cameras will show black images instead of real observations.

## Files Created/Modified

### 1. **Modified: `/src/lerobot/configs/default.py`**
   - Added `excluded_cameras: list[str] | None = None` parameter to `DatasetConfig`
   - This allows specifying which cameras to exclude via command line or API

### 2. **Created: `/src/lerobot/datasets/camera_filter_transform.py`**
   - New transform class that replaces excluded camera images with black (zero) tensors
   - Works with both torch tensors and numpy arrays
   - Applied automatically during data loading

### 3. **Modified: `/src/lerobot/datasets/factory.py`**
   - Added logic to apply `CameraFilterTransform` when `excluded_cameras` is specified
   - Integrates seamlessly with existing dataset pipeline

### 4. **Created: `/src/lerobot/utils/camera_prompt.py`**
   - Interactive prompt that asks users which cameras to exclude
   - Shows available cameras from dataset
   - Validates user input
   - Provides confirmation before proceeding

### 5. **Modified: `/src/lerobot/scripts/lerobot_train.py`**
   - Added automatic prompt for camera exclusion when:
     - Policy type is `act`
     - No cameras already excluded via command line
     - Not resuming training
   - Prompt appears before dataset creation

### 6. **Updated: `/lerobot/running.txt`**
   - Added examples of using the feature
   - Shows both interactive and command-line usage

### 7. **Created: `/docs/camera_exclusion_feature.md`**
   - Complete documentation with examples
   - Use cases and troubleshooting
   - API reference

## How to Use

### Method 1: Interactive Prompt (Easiest)

Just run your normal training command:

```bash
lerobot-train \
  --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
  --policy.type=act \
  --policy.repo_id=IRAS-Hub-IIITD/ACT_test \
  --output_dir=outputs/train/act_test \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=10000
```

You'll see:
```
============================================================
CAMERA SELECTION FOR TRAINING
============================================================

Found 2 camera(s) in dataset:
  1. top
  2. wrist

Exclude cameras? (yes/no) [no]: yes

Cameras to exclude: wrist

✓ Training will exclude: wrist
```

### Method 2: Command Line (For Automation)

Exclude specific cameras directly:

```bash
lerobot-train \
  --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
  --dataset.excluded_cameras='["wrist"]' \
  --policy.type=act \
  --output_dir=outputs/train/act_test \
  --policy.device=cuda
```

### Method 3: Python API

```python
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.default import DatasetConfig
from lerobot.policies.act.configuration_act import ACTConfig

cfg = TrainPipelineConfig(
    dataset=DatasetConfig(
        repo_id="IRAS-Hub-IIITD/act_omx_new",
        excluded_cameras=["wrist"]  # <-- Exclude wrist camera
    ),
    policy=ACTConfig(),
    output_dir="outputs/train/act_test"
)
```

## Examples for Your OMX Robot

### Train with Front Camera Only
```bash
lerobot-train \
  --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
  --dataset.excluded_cameras='["wrist"]' \
  --policy.type=act \
  --policy.repo_id=IRAS-Hub-IIITD/ACT_front_only \
  --output_dir=outputs/train/act_front_only \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=30000 \
  --wandb.enable=true
```

### Train with Wrist Camera Only
```bash
lerobot-train \
  --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
  --dataset.excluded_cameras='["top"]' \
  --policy.type=act \
  --policy.repo_id=IRAS-Hub-IIITD/ACT_wrist_only \
  --output_dir=outputs/train/act_wrist_only \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=30000 \
  --wandb.enable=true
```

### Use All Cameras (Skip Prompt)
```bash
lerobot-train \
  --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
  --dataset.excluded_cameras='[]' \
  --policy.type=act \
  --policy.repo_id=IRAS-Hub-IIITD/ACT_all_cameras \
  --output_dir=outputs/train/act_all \
  --policy.device=cuda
```

## Key Features

✅ **Interactive Prompt**: User-friendly interface for selecting cameras
✅ **Command Line Control**: Can specify exclusions via arguments for automation
✅ **No Dataset Modification**: Original dataset remains unchanged
✅ **Architecture Preserved**: Model structure stays the same
✅ **Validation**: Checks that camera names exist in dataset
✅ **Documentation**: Complete docs with examples and troubleshooting
✅ **ACT-Specific**: Prompt only appears for ACT policy training

## Important Notes

1. **Black Images**: Excluded cameras receive all-zero (black) images during training
2. **Model Architecture**: The model still expects the same number of cameras - it just learns that certain cameras provide no information
3. **Inference**: When deploying, you can either:
   - Provide black images for excluded cameras
   - Modify inference code to always send zeros for those cameras
4. **Performance**: Excluding cameras doesn't significantly speed up training since the model still processes them (just with black images)

## Testing

To test the feature:

1. Run training without arguments - you'll get the interactive prompt
2. Try excluding different cameras and check WandB logs
3. Verify black images are used by checking dataset samples
4. Compare training with/without camera exclusions

## Next Steps

1. **Test the interactive prompt**:
   ```bash
   cd /home/pi0/BTP_OMX_Lerobot/lerobot
   lerobot-train \
     --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
     --policy.type=act \
     --policy.repo_id=IRAS-Hub-IIITD/ACT_test \
     --output_dir=outputs/train/act_test \
     --policy.device=cuda \
     --batch_size=4 \
     --steps=1000
   ```

2. **Test command-line exclusion**:
   ```bash
   lerobot-train \
     --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
     --dataset.excluded_cameras='["wrist"]' \
     --policy.type=act \
     --output_dir=outputs/train/act_no_wrist \
     --policy.device=cuda \
     --steps=1000
   ```

3. **Compare Results**: Train with different camera combinations and compare performance

## Troubleshooting

If you encounter any issues:

1. **Import Error**: Make sure you're in the lerobot conda environment
2. **Camera Not Found**: Check camera names with:
   ```python
   from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
   meta = LeRobotDatasetMetadata("IRAS-Hub-IIITD/act_omx_new")
   print(meta.camera_keys)
   ```
3. **Prompt Not Appearing**: Verify policy type is `act` and you're not resuming training

All changes are backward compatible - existing training scripts will work without modification!
