from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import CLASS_NAMES, ensure_dir, list_images, open_image_size, read_yolo_labels, xyxy_to_coco, yolo_label_path, yolo_to_xyxy


def convert_split(dataset: Path, split: str, output: Path) -> dict:
    images = []
    annotations = []
    ann_id = 1
    image_dir = dataset / split / "images"
    for image_id, image_path in enumerate(list_images(image_dir), start=1):
        width, height = open_image_size(image_path)
        images.append({"id": image_id, "file_name": image_path.name, "width": width, "height": height})
        labels = [row for row in read_yolo_labels(yolo_label_path(image_path, dataset)) if "error" not in row]
        for label in labels:
            class_id = int(label["class_id"])
            box = yolo_to_xyxy(label, width, height)
            coco_box = xyxy_to_coco(box)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": class_id + 1,
                    "bbox": coco_box,
                    "area": coco_box[2] * coco_box[3],
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": idx + 1, "name": name} for idx, name in enumerate(CLASS_NAMES)],
    }
    ensure_dir(output / "annotations")
    (output / "annotations" / f"instances_{split}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"split": split, "images": len(images), "annotations": len(annotations)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO labels to COCO annotations for D-FINE.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = ensure_dir(args.output)
    summary = [convert_split(args.dataset, split, output) for split in ["train", "valid", "test"]]
    (output / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
