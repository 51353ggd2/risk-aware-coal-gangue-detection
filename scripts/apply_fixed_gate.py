from __future__ import annotations

import argparse
import csv
from pathlib import Path

from common import ensure_dir, write_csv, write_json


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def selected_by_fixed_gate(row: dict, pred_count_threshold: int, det_score_threshold: float, max_pred_iou_threshold: float) -> bool:
    conditions = [
        as_float(row, "predicted_object_count", as_float(row, "pred_count")) >= pred_count_threshold,
        as_float(row, "detector_score_eval", as_float(row, "score")) <= det_score_threshold,
        as_float(row, "max_pred_iou") >= max_pred_iou_threshold,
    ]
    return sum(bool(x) for x in conditions) >= 2


def apply_gate(args: argparse.Namespace) -> None:
    output = ensure_dir(args.output)
    rows = read_rows(args.predictions)
    reviewed = []
    original_correct = 0
    final_correct = 0
    corrected_errors = 0
    false_corrections = 0

    for row in rows:
        gt = int(float(row.get("gt_class_id_eval", row.get("gt_class_id", -1))))
        det = int(float(row.get("detector_pred_class_id_eval", row.get("pred_class_id", -2))))
        reid = int(float(row.get("reid_pred_class", -3)))
        original_is_correct = det == gt
        selected = selected_by_fixed_gate(row, args.pred_count_threshold, args.det_score_threshold, args.max_pred_iou_threshold)
        accept = (
            selected
            and reid != det
            and as_float(row, "reid_confidence") >= args.reid_conf_threshold
            and as_float(row, "reid_margin") >= args.reid_margin_threshold
        )
        final = reid if accept else det
        final_is_correct = final == gt
        original_correct += int(original_is_correct)
        final_correct += int(final_is_correct)
        corrected_errors += int((not original_is_correct) and final_is_correct)
        false_corrections += int(original_is_correct and (not final_is_correct))
        out = dict(row)
        out.update({"gate_selected": int(selected), "replacement_accepted": int(accept), "final_pred_class_id": final, "final_correct": int(final_is_correct)})
        if selected:
            reviewed.append(out)

    summary = {
        "total_samples": len(rows),
        "review_count": len(reviewed),
        "review_ratio": len(reviewed) / len(rows) if rows else 0.0,
        "original_correct": original_correct,
        "final_correct": final_correct,
        "corrected_errors": corrected_errors,
        "false_corrections": false_corrections,
        "net_correct_gain": final_correct - original_correct,
        "localized_accuracy_before": original_correct / len(rows) if rows else 0.0,
        "localized_accuracy_after": final_correct / len(rows) if rows else 0.0,
    }
    write_csv(output / "reviewed_samples.csv", reviewed)
    write_json(output / "fixed_gate_summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply a fixed risk gate to crop reclassification predictions.")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pred-count-threshold", type=int, default=10)
    parser.add_argument("--det-score-threshold", type=float, default=0.5476)
    parser.add_argument("--max-pred-iou-threshold", type=float, default=0.30)
    parser.add_argument("--padding-tag", default="pad_20")
    parser.add_argument("--reid-conf-threshold", type=float, default=0.50)
    parser.add_argument("--reid-margin-threshold", type=float, default=0.20)
    args = parser.parse_args()
    apply_gate(args)


if __name__ == "__main__":
    main()
