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
| `evaluation/` | Plant detection and plant-level seed counting metrics of the paper | `evaluate.py` |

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

The data loader expects the following layout:

```
data_root/
  train/
    xxx.jpg
    xxx_point.txt   # one seed per line:  x y
    xxx_box.txt     # one plant per line: x1 y1 x2 y2
  test/
    xxx.jpg
    xxx_point.txt
    xxx_box.txt
```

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

## Inference

```bash
# Joint models
cd joint_parallel      # or joint_seed2ind / joint_ind2seed
python run_test_multitask.py --backbone convnextv2_base \
    --model_root /path/to/checkpoints/joint_parallel --ckpt_name best.pth \
    --root_dir /path/to/data_root/test --output_root /path/to/outputs \
    --point_thr 0.5 --det_thr 0.5
# saves post-processed plant boxes and seed points (no metrics are computed)

# Seed detector
cd separate_seed_point
python run_test_crowd.py --backbone convnextv2_base \
    --weight_path /path/to/checkpoints/seed_full/best.pth \
    --image_dir /path/to/data_root/test --output_dir /path/to/outputs/seed_full

# Plant detector
cd ../separate_plant_box
python run_test_det.py --backbone convnextv2_base \
    --ckpt_path /path/to/checkpoints/box_rgb/best.pth \
    --data_root /path/to/data_root/test --output_dir /path/to/outputs/box_rgb

# Seed detector inside predicted plant boxes (Separate-Ind2Seed)
cd ../separate_seed_point
python run_test_crowd.py --backbone convnextv2_base --infer_mode crop \
    --weight_path /path/to/checkpoints/seed_crop/best.pth \
    --box_dir /path/to/outputs/box_rgb/pred_boxes \
    --image_dir /path/to/data_root/test --output_dir /path/to/outputs/seed_crop
```

### Post-processing of plant boxes

The scripts that predict plant boxes (the three joint models and `separate_plant_box`) apply the same rule-based post-processing before saving (`box_postprocess.py`):

1. **Merged boxes**: a large box enclosing other boxes is removed (or, when the enclosed boxes duplicate each other, they are removed instead).
2. **Partial duplicates**: a smaller box mostly covered by a similar-height larger box is removed.
3. **Border boxes**: a small, isolated box touching the image border is removed.

Trained weights are not included in this repository.

## Evaluation

`evaluation/evaluate.py` computes the plant detection and plant-level seed counting metrics reported in the paper. The same procedure is used for all six configurations. The ground truth is the `test` folder of the [Kaggle dataset](https://www.kaggle.com/datasets/gyujinjangag/uav-based-soybean-seed-and-ind-plant-detection).

```bash
cd evaluation
python evaluate.py --gt_dir /path/to/data_root/test \
    --pred_boxes /path/to/outputs/pred_boxes --pred_points /path/to/outputs/pred_points \
    --out_dir eval_results
```

Use the `pred_boxes` and `pred_points` folders written by the inference scripts. For the **Separate** variants, take the boxes from the plant detector and the points from the seed detector. The script writes `per_plant.csv` (one row per plant) and `summary.csv` (all, front-lit and backlit images).

### Plant detection (object detection)

- Predicted boxes are matched to ground-truth boxes one-to-one, greedily in descending order of confidence, at IoU ≥ 0.5.
- A matched prediction is a true positive (TP), an unmatched prediction a false positive (FP), and an unmatched ground-truth box a false negative (FN).
- Reported metrics: precision, recall, F1, AP50 (all-point interpolation of the precision–recall curve over the whole test set) and the mean IoU of the matched pairs.

### Plant-level seed counting

- Ground-truth count of a plant: number of annotated seed points inside its ground-truth box.
- Predicted count: number of predicted seed points inside the **matched predicted box**, so that plant detection errors propagate into the count.
- No exclusive assignment is applied: a point inside several boxes is counted for each of them.
- **TP only**: matched plants. **Total**: matched plants, FN plants (predicted count 0) and FP plants (ground-truth count 0).
- Reported metrics, with ground-truth count *t* and predicted count *p* of *n* plants:

| Metric | Definition |
|---|---|
| R² | 1 − Σ(t − p)² / Σ(t − mean t)² (coefficient of determination) |
| RMSE | √(Σ(t − p)² / n) |
| rRMSE (%) | RMSE / (max t − min t) × 100 |
| MAE | Σ\|t − p\| / n |
| rMAE (%) | MAE / mean t × 100 |
| Acc (%) | 100 − rMAE |

### Ignore regions

- Plants cut by the left or right image border (box edge within 30 pixels) are not counted as FN, and predictions matched to them or touching the border are not counted as FP.
- In the images listed in `evaluation/neighbor_row_images.txt`, plants of adjacent, non-sampled rows are visible and not annotated; unmatched predictions there are not counted as FP.

`evaluate.py` evaluates the box files as given (post-processing is applied at inference).

## Acknowledgements and license

The point-detection components are adapted from [P2PNet](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet) (Song et al., 2021, *Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework*). The original license terms are retained in [`LICENSE`](LICENSE).

## Citation

If you use this code or dataset, please cite the associated manuscript (citation details will be updated upon publication).

## Contact

Hak-Jin Kim (corresponding author), Department of Biosystems Engineering, Seoul National University — kimhj69@snu.ac.kr
