from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import box_iom, box_iou, ensure_dir, list_images, open_image_size, read_yolo_labels, write_csv, write_json, yolo_label_path, yolo_to_xyxy


def bhattacharyya_distance(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    hist_a = hist_a.astype(float)
    hist_b = hist_b.astype(float)
    hist_a = hist_a / max(hist_a.sum(), 1e-12)
    hist_b = hist_b / max(hist_b.sum(), 1e-12)
    coeff = np.sqrt(hist_a * hist_b).sum()
    coeff = min(max(coeff, 0.0), 1.0)
    return float(np.sqrt(max(0.0, 1.0 - coeff)))


def target_background_distance(image_path: Path, box: np.ndarray, ring_ratio: float = 0.2) -> float:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return float("nan")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    rx1 = int(max(0, np.floor(x1 - ring_ratio * bw)))
    ry1 = int(max(0, np.floor(y1 - ring_ratio * bh)))
    rx2 = int(min(width, np.ceil(x2 + ring_ratio * bw)))
    ry2 = int(min(height, np.ceil(y2 + ring_ratio * bh)))
    ix1, iy1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
    ix2, iy2 = int(min(width, np.ceil(x2))), int(min(height, np.ceil(y2)))
    target = image[iy1:iy2, ix1:ix2]
    ring = image[ry1:ry2, rx1:rx2].copy()
    ring[(iy1 - ry1):(iy2 - ry1), (ix1 - rx1):(ix2 - rx1)] = 0
    if target.size == 0 or ring.size == 0:
        return float("nan")
    hist_t = cv2.calcHist([target], [0], None, [32], [0, 256]).ravel()
    hist_b = cv2.calcHist([ring], [0], None, [32], [0, 256]).ravel()
    return bhattacharyya_distance(hist_t, hist_b)


def analyze(dataset: Path, output: Path, small_area_ratio: float = 0.01, overlap_iou: float = 0.10, overlap_iom: float = 0.30) -> None:
    output = ensure_dir(output)
    object_rows = []
    image_rows = []

    for split in ["train", "valid", "test"]:
        for image_path in list_images(dataset / split / "images"):
            width, height = open_image_size(image_path)
            labels = [row for row in read_yolo_labels(yolo_label_path(image_path, dataset)) if "error" not in row]
            boxes = [yolo_to_xyxy(label, width, height) for label in labels]
            max_pair_iou = [0.0] * len(boxes)
            max_pair_iom = [0.0] * len(boxes)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    iou = box_iou(boxes[i], boxes[j])
                    iom = box_iom(boxes[i], boxes[j])
                    max_pair_iou[i] = max(max_pair_iou[i], iou)
                    max_pair_iou[j] = max(max_pair_iou[j], iou)
                    max_pair_iom[i] = max(max_pair_iom[i], iom)
                    max_pair_iom[j] = max(max_pair_iom[j], iom)
            for idx, (label, box) in enumerate(zip(labels, boxes)):
                x1, y1, x2, y2 = box
                area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1.0, width * height)
                contrast_distance = target_background_distance(image_path, box)
                object_rows.append(
                    {
                        "split": split,
                        "image": image_path.name,
                        "object_index": idx,
                        "class_id": int(label["class_id"]),
                        "class_name": "coal" if int(label["class_id"]) == 0 else "gangue",
                        "area_ratio": area_ratio,
                        "max_iou": max_pair_iou[idx],
                        "max_iom": max_pair_iom[idx],
                        "contrast_distance": contrast_distance,
                    }
                )
            image_rows.append({"split": split, "image": image_path.name, "object_count": len(labels)})

    train_counts = [row["object_count"] for row in image_rows if row["split"] == "train"]
    dense_threshold = int(np.percentile(train_counts, 75)) if train_counts else 10
    train_contrast = [row["contrast_distance"] for row in object_rows if row["split"] == "train" and np.isfinite(row["contrast_distance"])]
    contrast_threshold = float(np.percentile(train_contrast, 25)) if train_contrast else 0.0

    for row in object_rows:
        row["is_small"] = int(row["area_ratio"] < small_area_ratio)
        row["is_overlap"] = int(row["max_iou"] >= overlap_iou or row["max_iom"] >= overlap_iom)
        row["is_low_contrast"] = int(np.isfinite(row["contrast_distance"]) and row["contrast_distance"] <= contrast_threshold)

    count_by_image = {(row["split"], row["image"]): row["object_count"] for row in image_rows}
    for row in image_rows:
        row["is_dense"] = int(row["object_count"] >= dense_threshold)

    table_rows = []
    for split in ["train", "valid", "test", "all"]:
        rows = object_rows if split == "all" else [row for row in object_rows if row["split"] == split]
        image_subset = image_rows if split == "all" else [row for row in image_rows if row["split"] == split]
        dense_images = sum(row["is_dense"] for row in image_subset)
        table_rows.append(
            {
                "split": split,
                "images_total": len(image_subset),
                "objects_total": len(rows),
                "small_objects": sum(row["is_small"] for row in rows),
                "overlap_objects": sum(row["is_overlap"] for row in rows),
                "low_contrast_objects": sum(row["is_low_contrast"] for row in rows),
                "dense_images": dense_images,
            }
        )

    write_csv(output / "object_complexity.csv", object_rows)
    write_csv(output / "image_complexity.csv", image_rows)
    write_csv(output / "complex_subset_summary.csv", table_rows)
    write_json(
        output / "thresholds.json",
        {
            "small_area_ratio": small_area_ratio,
            "dense_object_count_threshold": dense_threshold,
            "overlap_iou_threshold": overlap_iou,
            "overlap_iom_threshold": overlap_iom,
            "low_contrast_distance_threshold": contrast_threshold,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build complex-scene subsets for a YOLO-style dataset.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--small-area-ratio", type=float, default=0.01)
    parser.add_argument("--overlap-iou", type=float, default=0.10)
    parser.add_argument("--overlap-iom", type=float, default=0.30)
    args = parser.parse_args()
    analyze(args.dataset, args.output, args.small_area_ratio, args.overlap_iou, args.overlap_iom)


if __name__ == "__main__":
    main()
