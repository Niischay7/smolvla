# Camera Exclusion Feature for ACT Training

This feature allows you to train ACT policies while excluding specific camera observations, replacing them with black images. This is useful when you want to:

- Train on a subset of cameras to reduce computational cost
- Test the importance of different camera views
- Fine-tune a policy with fewer cameras than used in data collection

## How It Works

When you exclude a camera (e.g., "wrist"), the training process will:
1. Load all camera observations from the dataset
2. Replace the excluded camera's images with black (all-zero) images
3. Train the policy as normal, but with black images for the excluded cameras

The model architecture remains unchanged - it still expects the same number of cameras, but learns that certain cameras provide no useful information.

## Usage

### Option 1: Interactive Prompt (Recommended)

When training with ACT policy, you'll be prompted interactively:

```bash
lerobot-train \
  --dataset.repo_id=YourUser/your_dataset \
  --policy.type=act \
  --policy.repo_id=YourUser/your_policy \
  --output_dir=outputs/train/act_test \
  --policy.device=cuda \
  --wandb.enable=true
```

The training script will display:
```
============================================================
CAMERA SELECTION FOR TRAINING
============================================================

Found 2 camera(s) in dataset:
  1. top
  2. wrist

------------------------------------------------------------
Do you want to exclude any cameras from training?
(Excluded cameras will be replaced with black images)
------------------------------------------------------------

Exclude cameras? (yes/no) [no]: yes

Enter camera names to exclude (comma-separated)
Available: top, wrist
Example: wrist,side

Cameras to exclude: wrist

============================================================
Cameras to be EXCLUDED (black images): wrist
Cameras to be USED for training: top
============================================================

Confirm? (yes/no) [yes]: yes

✓ Training will exclude: wrist
```

### Option 2: Command Line Argument

Specify excluded cameras directly:

```bash
lerobot-train \
  --dataset.repo_id=YourUser/your_dataset \
  --dataset.excluded_cameras='["wrist"]' \
  --policy.type=act \
  --policy.repo_id=YourUser/your_policy \
  --output_dir=outputs/train/act_test \
  --policy.device=cuda
```

Exclude multiple cameras:

```bash
lerobot-train \
  --dataset.repo_id=YourUser/your_dataset \
  --dataset.excluded_cameras='["wrist","side"]' \
  --policy.type=act \
  --policy.repo_id=YourUser/your_policy \
  --output_dir=outputs/train/act_test \
  --policy.device=cuda
```

### Option 3: Python API

```python
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.default import DatasetConfig
from lerobot.policies.act.configuration_act import ACTConfig

# Configure dataset with excluded cameras
dataset_config = DatasetConfig(
    repo_id="YourUser/your_dataset",
    excluded_cameras=["wrist"]  # Exclude wrist camera
)

# Configure ACT policy
policy_config = ACTConfig()

# Create training config
train_config = TrainPipelineConfig(
    dataset=dataset_config,
    policy=policy_config,
    output_dir="outputs/train/act_test",
    steps=10000
)

# Training will now use black images for wrist camera
```

## Use Cases

### 1. Training with Front Camera Only

```bash
# Your dataset has: top, wrist
# You want to use only: top
lerobot-train \
  --dataset.repo_id=YourUser/your_dataset \
  --dataset.excluded_cameras='["wrist"]' \
  --policy.type=act \
  --output_dir=outputs/train/act_front_only
```

### 2. Ablation Study

Test the contribution of each camera:

```bash
# Baseline: All cameras
lerobot-train --dataset.repo_id=YourUser/ds --policy.type=act --output_dir=outputs/all

# Without wrist camera
lerobot-train --dataset.repo_id=YourUser/ds --dataset.excluded_cameras='["wrist"]' --policy.type=act --output_dir=outputs/no_wrist

# Without top camera
lerobot-train --dataset.repo_id=YourUser/ds --dataset.excluded_cameras='["top"]' --policy.type=act --output_dir=outputs/no_top
```

### 3. Reducing Training Cost

If one camera has high resolution and slows training:

```bash
lerobot-train \
  --dataset.repo_id=YourUser/your_dataset \
  --dataset.excluded_cameras='["high_res_camera"]' \
  --policy.type=act \
  --batch_size=16  # Can use larger batch size now
```

## Technical Details

### Implementation

1. **DatasetConfig**: Added `excluded_cameras` parameter (list of camera names)
2. **CameraFilterTransform**: Transform that zeros out excluded camera images
3. **Dataset Factory**: Applies transform automatically when `excluded_cameras` is set
4. **Interactive Prompt**: Asks user during training start (for ACT policy only)

### Camera Name Format

Camera names should match the suffix of `observation.images.*` keys in your dataset:

- Dataset key: `observation.images.top` → Camera name: `top`
- Dataset key: `observation.images.wrist` → Camera name: `wrist`
- Dataset key: `observation.images.side_view` → Camera name: `side_view`

### When Prompt Appears

The interactive prompt will appear when:
- ✅ Policy type is `act`
- ✅ `--dataset.excluded_cameras` is NOT specified
- ✅ Training is NOT resuming (`--resume=false` or not set)
- ✅ Dataset contains camera observations

The prompt will NOT appear when:
- ❌ Cameras already excluded via command line
- ❌ Resuming training (`--resume=true`)
- ❌ Policy type is not ACT
- ❌ No cameras in dataset

### Skipping the Prompt

To skip the interactive prompt:

```bash
# Method 1: Specify empty list (use all cameras)
lerobot-train --dataset.excluded_cameras='[]' ...

# Method 2: Specify cameras to exclude
lerobot-train --dataset.excluded_cameras='["wrist"]' ...
```

## Important Notes

1. **Model Architecture**: The excluded camera still occupies the same space in the model. The model learns that this camera provides no information (all zeros).

2. **Inference**: When deploying the trained policy, you must provide the same cameras. Excluded cameras should send black images or you can modify the inference code to always send zeros for excluded cameras.

3. **Dataset Integrity**: The original dataset is never modified. The camera filtering happens during data loading in training.

4. **Performance**: Excluding cameras with black images still requires processing those images through the vision backbone, so it may not significantly speed up training. For real speedups, you'd need to modify the model architecture.

5. **Statistics**: Even for excluded cameras, their normalization statistics are computed from the original (non-black) images in the dataset.

## Troubleshooting

### Camera Not Found
```
❌ Invalid camera name(s): wrst
   Available cameras: top, wrist
```
**Solution**: Check camera name spelling. Use exact names from dataset.

### No Cameras in Dataset
```
No cameras found in dataset. Skipping camera exclusion prompt.
```
**Solution**: Your dataset has no camera observations. This feature only works with vision-based datasets.

### Prompt Doesn't Appear
**Solution**: 
- Make sure you're using `--policy.type=act`
- Don't specify `--dataset.excluded_cameras` if you want the prompt
- Check that you're not resuming training (`--resume=true`)

## Examples from OMX Robot

```bash
# OMX robot typically has: top, wrist

# Train with top camera only
lerobot-train \
  --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
  --dataset.excluded_cameras='["wrist"]' \
  --policy.type=act \
  --policy.repo_id=IRAS-Hub-IIITD/ACT_top_only \
  --output_dir=outputs/train/act_top_only \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=30000

# Train with wrist camera only
lerobot-train \
  --dataset.repo_id=IRAS-Hub-IIITD/act_omx_new \
  --dataset.excluded_cameras='["top"]' \
  --policy.type=act \
  --policy.repo_id=IRAS-Hub-IIITD/ACT_wrist_only \
  --output_dir=outputs/train/act_wrist_only \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=30000
```

## API Reference

### DatasetConfig.excluded_cameras

**Type**: `list[str] | None`

**Default**: `None` (use all cameras)

**Description**: List of camera names to exclude from training. Camera images will be replaced with black (all-zero) tensors.

**Example**:
```python
DatasetConfig(
    repo_id="user/dataset",
    excluded_cameras=["wrist", "side"]
)
```

### prompt_for_camera_exclusion()

**Location**: `lerobot.utils.camera_prompt`

**Signature**:
```python
def prompt_for_camera_exclusion(
    repo_id: str,
    root: str | None = None,
    revision: str | None = None,
    interactive: bool = True
) -> list[str]
```

**Parameters**:
- `repo_id`: Dataset repository ID
- `root`: Optional dataset root directory
- `revision`: Optional dataset revision
- `interactive`: If False, returns empty list without prompting

**Returns**: List of camera names to exclude

**Example**:
```python
from lerobot.utils.camera_prompt import prompt_for_camera_exclusion

excluded = prompt_for_camera_exclusion(
    repo_id="user/dataset",
    interactive=True
)
print(f"Excluding: {excluded}")
```

### CameraFilterTransform

**Location**: `lerobot.datasets.camera_filter_transform`

**Signature**:
```python
class CameraFilterTransform:
    def __init__(self, excluded_cameras: list[str] | None = None)
    def __call__(self, batch: dict) -> dict
```

**Example**:
```python
from lerobot.datasets.camera_filter_transform import CameraFilterTransform

transform = CameraFilterTransform(excluded_cameras=["wrist"])
filtered_batch = transform(batch)
```
