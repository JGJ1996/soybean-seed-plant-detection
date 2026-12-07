# Joint Seed–Individual Plant Detection for Soybean (Telephoto UAV Imagery)

Official code for the manuscript **"A Multi-Task Deep Learning Framework for Individual Plant-Level Soybean Seed Counting and Yield Mapping Using Telephoto UAV Imagery"**.

The framework detects **seeds as points** and **individual plants as bounding boxes** from telephoto UAV RGB images, and attributes every detected seed to its parent plant. This repository contains the six architectures compared in the paper, defined by two design dimensions:

- **Task integration**: *Joint* (one multi-task network) vs. *Separate* (two independent networks)
- **Task arrangement**: *Parallel*, *Seed2Ind* (seed detection guides plant detection), *Ind2Seed* (plant detection guides seed detection)

All models use a ConvNeXtV2 backbone with an FPN neck. Seed detection follows the point-based P2PNet design; individual plant detection follows a Faster R-CNN-style pipeline (RPN + RoIAlign).

## Repository layout

| Folder | Role in the paper | Entry points |
|---|---|---|
| `joint_parallel/` | **Joint-Parallel** | `train.py`, `run_test_multitask.py` |
| `joint_seed2ind/` | **Joint-Seed2Ind** (seed probability map is fused into the FPN features before plant detection) | `train.py`, `run_test_multitask.py` |
| `joint_ind2seed/` | **Joint-Ind2Seed** (plant proposals are refined with RoIAlign and seed detection runs inside each RoI) | `train.py`, `run_test_multitask.py` |
| `separate_seed_point/` | Seed (point) detector used by the **Separate** variants | `train.py`, `run_test_crowd.py` |
| `separate_plant_box/` | Plant (box) detector used by the **Separate** variants | `train.py`, `run_test_det.py` |

The three **Separate** variants are built from the last two folders:

| Variant | Seed detector (`separate_seed_point`) | Plant detector (`separate_plant_box`) |
|---|---|---|
| Separate-Parallel | `--train_mode full` (full image) | default (RGB input) |
| Separate-Seed2Ind | `--train_mode full` | `--use_point_map` (seed point map is concatenated to the RGB image as an extra input channel) |
| Separate-Ind2Seed | `--train_mode crop --crop_resize 256` (trained and applied on plant crops resized to 256×256) | default (RGB input) |

Each folder is self-contained (`models/`, `engine.py`, `crowd_datasets/`, `util/`).

## Installation

```bash
python -m venv venv && source venv/bin/activate   # optional
pip install -r requirements.txt
```

A CUDA-enabled PyTorch build is recommended (the experiments in the paper used one NVIDIA A100 GPU).

## Dataset

The dataset (651 telephoto UAV images, 5,553 plant bounding boxes, 503,363 seed point annotations) is available on Kaggle:

https://www.kaggle.com/datasets/gyujinjangag/uav-based-soybean-seed-and-ind-plant-detection

The Kaggle release is a single folder of 651 images. In the paper, the data were split by crop row so that no plant appears in both model development and testing: rows 1–7 at each site were used for development (332 training and 143 validation images) and rows 8–10 for testing (176 images).

Arrange the images as follows:

```
data_root/
  train/            # training images (rows 1–7)
    xxx.jpg
    xxx_point.txt   # one seed per line:  x y
    xxx_box.txt     # one plant per line: x1 y1 x2 y2
  test/             # VALIDATION images (rows 1–7): read by train.py for early stopping
    ...             #   and checkpoint selection only
test_root/          # held-out TEST images (rows 8–10): used only with the run_test_* scripts
  xxx.jpg
  xxx_point.txt
  xxx_box.txt
```

> **Note:** the folder name `test/` inside `data_root` is kept for compatibility with the P2PNet-style data loader (`crowd_datasets/SHHA/SHHA.py`). During training it serves only as the validation set. Do not place the held-out test images (rows 8–10) in `data_root/test/`.

## Training

Settings reported in the paper: ConvNeXtV2-Base backbone, 100 epochs, AdamW (learning rate 1e-4, backbone learning rate 1e-5, weight decay 1e-4), gradient clipping with a maximum norm of 0.1, input size 1024×1024. The examples below use these values.

**Joint models** (run inside the corresponding folder):

```bash
cd joint_parallel      # or joint_seed2ind / joint_ind2seed
python train.py --dataset_file SHHA --data_root /path/to/data_root \
    --backbone convnextv2_base --epochs 100 --batch_size 4 \
    --lr 1e-4 --lr_backbone 1e-5 --weight_decay 1e-4 --clip_max_norm 0.1 \
    --checkpoints_dir /path/to/checkpoints/joint_parallel --gpu_id 0 --amp
```

**Separate models**:

```bash
# Seed detector, full images (Separate-Parallel / Separate-Seed2Ind)
cd separate_seed_point
python train.py --dataset_file SHHA --data_root /path/to/data_root \
    --backbone convnextv2_base --epochs 100 --train_mode full \
    --checkpoints_dir /path/to/checkpoints/seed_full --gpu_id 0

# Seed detector, plant crops (Separate-Ind2Seed)
python train.py --dataset_file SHHA --data_root /path/to/data_root \
    --backbone convnextv2_base --epochs 100 --train_mode crop --crop_resize 256 \
    --checkpoints_dir /path/to/checkpoints/seed_crop --gpu_id 0

# Plant detector with RGB input (Separate-Parallel / Separate-Ind2Seed)
cd ../separate_plant_box
python train.py --dataset_file SHHA --data_root /path/to/data_root \
    --backbone convnextv2_base --epochs 100 \
    --output_dir /path/to/checkpoints/box_rgb --gpu_id 0

# Plant detector with seed point map as an extra input channel (Separate-Seed2Ind)
python train.py --dataset_file SHHA --data_root /path/to/data_root \
    --backbone convnextv2_base --epochs 100 --use_point_map --point_sigma 5.0 \
    --output_dir /path/to/checkpoints/box_pointmap --gpu_id 0
```

Run `python train.py --help` in each folder for the full list of options (loss weights, early stopping, training schedule, etc.).

## Inference and evaluation

Run inference on the held-out test images (rows 8–10), not on the validation folder.

```bash
# Joint models
cd joint_parallel      # or joint_seed2ind / joint_ind2seed
python run_test_multitask.py --backbone convnextv2_base \
    --model_root /path/to/checkpoints/joint_parallel --ckpt_name best.pth \
    --root_dir /path/to/test_root --output_root /path/to/outputs \
    --point_thr 0.5 --det_thr 0.5 --iou_thr 0.5

# Seed detector
cd separate_seed_point
python run_test_crowd.py --backbone convnextv2_base \
    --weight_path /path/to/checkpoints/seed_full/best.pth \
    --image_dir /path/to/test_root --output_dir /path/to/outputs

# Plant detector
cd ../separate_plant_box
python run_test_det.py --backbone convnextv2_base \
    --ckpt_path /path/to/checkpoints/box_rgb/best.pth \
    --data_root /path/to/test_root --output_dir /path/to/outputs
```

Trained weights are not included in this repository.

## Acknowledgements and license

The point-detection components are adapted from [P2PNet](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet) (Song et al., 2021, *Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework*). The original license terms are retained in [`LICENSE`](LICENSE).

## Citation

If you use this code or dataset, please cite the associated manuscript (citation details will be updated upon publication).

## Contact

Hak-Jin Kim (corresponding author), Department of Biosystems Engineering, Seoul National University — kimhj69@snu.ac.kr
