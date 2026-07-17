from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import box_iou, coco_to_xyxy, ensure_dir, write_csv, write_json


def load_gt(path: Path) -> tuple[dict, dict[int, list[dict]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    images = {int(row["id"]): row for row in payload["images"]}
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in payload["annotations"]:
        ann = dict(ann)
        ann["xyxy"] = coco_to_xyxy(ann["bbox"])
        anns_by_image[int(ann["image_id"])].append(ann)
    return images, anns_by_image


def load_predictions(path: Path, score_threshold: float) -> dict[int, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    preds_by_image: dict[int, list[dict]] = defaultdict(list)
    for index, pred in enumerate(payload):
        if float(pred.get("score", 0.0)) < score_threshold:
            continue
        pred = dict(pred)
        pred["prediction_id"] = f'{pred["image_id"]}_{index}'
        pred["xyxy"] = coco_to_xyxy(pred["bbox"])
        preds_by_image[int(pred["image_id"])].append(pred)
    for rows in preds_by_image.values():
        rows.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    return preds_by_image


def analyze(gt_json: Path, pred_json: Path, output: Path, iou_threshold: float = 0.5, score_threshold: float = 0.5, offset_iou_lower_bound: float = 0.1) -> None:
    output = ensure_dir(output)
    images, gt_by_image = load_gt(gt_json)
    pred_by_image = load_predictions(pred_json, score_threshold)
    rows = []
    confusion = {"coal_to_gangue": 0, "gangue_to_coal": 0}
    summary = {"correct": 0, "class_error": 0, "missed": 0, "false_positive": 0, "duplicate": 0, "localization_error": 0}

    for image_id, image in images.items():
        gt_rows = gt_by_image.get(image_id, [])
        pred_rows = pred_by_image.get(image_id, [])
        used_gt = set()
        used_pred = set()

        candidate_pairs = []
        for gi, gt in enumerate(gt_rows):
            for pi, pred in enumerate(pred_rows):
                iou = box_iou(gt["xyxy"], pred["xyxy"])
                if iou >= iou_threshold:
                    candidate_pairs.append((iou, gi, pi))
        candidate_pairs.sort(reverse=True)

        for iou, gi, pi in candidate_pairs:
            if gi in used_gt or pi in used_pred:
                continue
            gt = gt_rows[gi]
            pred = pred_rows[pi]
            used_gt.add(gi)
            used_pred.add(pi)
            gt_class = int(gt["category_id"]) - 1
            pred_class = int(pred["category_id"]) - 1
            if gt_class == pred_class:
                error_type = "correct"
            else:
                error_type = "class_error"
                if gt_class == 0 and pred_class == 1:
                    confusion["coal_to_gangue"] += 1
                elif gt_class == 1 and pred_class == 0:
                    confusion["gangue_to_coal"] += 1
            summary[error_type] += 1
            rows.append(
                {
                    "image_id": image_id,
                    "file_name": image["file_name"],
                    "error_type": error_type,
                    "gt_class_id": gt_class,
                    "pred_class_id": pred_class,
                    "score": pred.get("score", ""),
                    "iou": iou,
                }
            )

        for gi, gt in enumerate(gt_rows):
            if gi not in used_gt:
                summary["missed"] += 1
                rows.append({"image_id": image_id, "file_name": image["file_name"], "error_type": "missed", "gt_class_id": int(gt["category_id"]) - 1})

        for pi, pred in enumerate(pred_rows):
            if pi in used_pred:
                continue
            max_iou = max([box_iou(pred["xyxy"], gt["xyxy"]) for gt in gt_rows], default=0.0)
            if max_iou >= iou_threshold:
                error_type = "duplicate"
            elif max_iou >= offset_iou_lower_bound:
                error_type = "localization_error"
            else:
                error_type = "false_positive"
            summary[error_type] += 1
            rows.append(
                {
                    "image_id": image_id,
                    "file_name": image["file_name"],
                    "error_type": error_type,
                    "pred_class_id": int(pred["category_id"]) - 1,
                    "score": pred.get("score", ""),
                    "iou": max_iou,
                }
            )

    write_csv(output / "matched_error_details.csv", rows)
    write_csv(output / "error_summary.csv", [{"error_type": key, "count": value} for key, value in summary.items()])
    write_csv(output / "class_confusion.csv", [{"direction": key, "count": value} for key, value in confusion.items()])
    write_json(output / "summary.json", {"settings": {"score_threshold": score_threshold, "iou_threshold": iou_threshold}, "summary": summary, "confusion": confusion})


def main() -> None:
    parser = argparse.ArgumentParser(description="Decompose detector errors by IoU matching.")
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--offset-iou-lower-bound", type=float, default=0.1)
    args = parser.parse_args()
    analyze(args.gt, args.pred, args.output, args.iou_threshold, args.score_threshold, args.offset_iou_lower_bound)


if __name__ == "__main__":
    main()
