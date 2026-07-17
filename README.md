# Risk-Aware Gated Reclassification for Coal-Gangue Detection

This repository contains the supplementary code and compact result tables used for a two-stage coal-gangue recognition workflow in complex conveyor-belt scenes.

The workflow contains four core parts:

1. Dataset quality checking for a YOLO-style coal-gangue dataset.
2. Complex-scene subset construction based on small objects, dense scenes, box overlap, and low target-background contrast.
3. Detector error decomposition using IoU-based matching between predictions and ground truth.
4. Predicted-box crop reclassification with a frozen DINOv2-based classifier and a risk-aware gate.

Large files are intentionally excluded, including raw images, cropped images, trained checkpoints, TensorBoard files, console logs, and detector repositories. Paths are provided through command-line arguments.

## Dataset Layout

The scripts assume a YOLO-style dataset:

```text
dataset_root/
  train/
    images/
    labels/
  valid/
    images/
    labels/
  test/
    images/
    labels/
```

Class ids:

```text
0 coal
1 gangue
```

## Key Commands

Run dataset quality checking:

```bash
python scripts/dataset_quality_check.py --dataset /path/to/dataset --output outputs/dataset_quality
```

Build complex-scene subsets:

```bash
python scripts/complex_scene_analysis.py --dataset /path/to/dataset --output outputs/complex_scenes
```

Convert YOLO annotations to COCO format for D-FINE:

```bash
python scripts/prepare_dfine_coco.py --dataset /path/to/dataset --output outputs/coco_dataset
```

Analyze detector errors from COCO-format predictions:

```bash
python scripts/detection_error_analysis.py --gt outputs/coco_dataset/annotations/instances_test.json --pred predictions.json --output outputs/error_analysis
```

Run predicted-box crop reclassification:

```bash
python scripts/crop_reclassification.py --image-dir /path/to/test/images --matched-predictions matched_predictions.csv --checkpoint /path/to/reid_checkpoint.pth --output outputs/reid --padding 0.2
```

Search observable risk-gate rules:

```bash
python scripts/gate_rule_search.py --predictions reid_predictions.csv --output outputs/gate_search
```

Apply a fixed gate:

```bash
python scripts/apply_fixed_gate.py --predictions reid_predictions.csv --output outputs/fixed_gate --pred-count-threshold 10 --det-score-threshold 0.5476 --max-pred-iou-threshold 0.30 --padding-tag pad_20 --reid-conf-threshold 0.50 --reid-margin-threshold 0.20
```

## Padding Rule

The crop padding ratio is applied per side. For a predicted box with width `w` and height `h`, a padding ratio `r` gives:

```text
x1' = x1 - r * w
y1' = y1 - r * h
x2' = x2 + r * w
y2' = y2 + r * h
```

The padded box is clipped to the image boundary. Crops are saved without resizing. Resize, interpolation, and normalization before DINOv2 inference are handled by the Hugging Face `AutoImageProcessor` associated with the selected DINOv2 model.

## Included Result Tables

The `results/` directory contains compact tables used to reproduce manuscript-level summaries. Per-image predictions, raw crops, and checkpoints are not included.
