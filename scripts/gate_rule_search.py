from __future__ import annotations

import argparse
import csv
from itertools import combinations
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


def detector_is_wrong(row: dict) -> bool:
    if "detector_correct" in row:
        return int(float(row["detector_correct"])) == 0
    return int(float(row.get("gt_class_id_eval", -1))) != int(float(row.get("detector_pred_class_id_eval", -2)))


def reid_replacement_corrects(row: dict, conf_threshold: float, margin_threshold: float) -> tuple[bool, bool]:
    reid_class = int(float(row.get("reid_pred_class", -1)))
    detector_class = int(float(row.get("detector_pred_class_id_eval", row.get("pred_class_id", -2))))
    gt_class = int(float(row.get("gt_class_id_eval", row.get("gt_class_id", -3))))
    confidence = as_float(row, "reid_confidence")
    margin = as_float(row, "reid_margin")
    accept = reid_class != detector_class and confidence >= conf_threshold and margin >= margin_threshold
    corrected = accept and reid_class == gt_class and detector_class != gt_class
    false_correction = accept and detector_class == gt_class and reid_class != gt_class
    return corrected, false_correction


def build_predicates(rows: list[dict]) -> list[tuple[str, list[bool]]]:
    det_scores = sorted({round(as_float(r, "detector_score_eval", as_float(r, "score")), 4) for r in rows})
    pred_counts = sorted({int(as_float(r, "predicted_object_count", as_float(r, "pred_count"))) for r in rows})
    max_ious = sorted({round(as_float(r, "max_pred_iou"), 2) for r in rows})
    score_thresholds = [q for q in det_scores if 0.30 <= q <= 0.90][:: max(1, len(det_scores) // 20 or 1)]
    count_thresholds = [q for q in pred_counts if q >= 2]
    iou_thresholds = [q for q in max_ious if q >= 0.05][:: max(1, len(max_ious) // 10 or 1)]
    predicates = []
    for threshold in score_thresholds:
        predicates.append((f"det_score <= {threshold:.4f}", [as_float(r, "detector_score_eval", as_float(r, "score")) <= threshold for r in rows]))
    for threshold in count_thresholds:
        predicates.append((f"pred_count >= {threshold}", [as_float(r, "predicted_object_count", as_float(r, "pred_count")) >= threshold for r in rows]))
    for threshold in iou_thresholds:
        predicates.append((f"max_pred_iou >= {threshold:.2f}", [as_float(r, "max_pred_iou") >= threshold for r in rows]))
    return predicates


def evaluate_rule(rows: list[dict], mask: list[bool], rule_text: str, conf_threshold: float, margin_threshold: float) -> dict:
    selected = [row for row, keep in zip(rows, mask) if keep]
    class_errors = [row for row in rows if detector_is_wrong(row)]
    selected_errors = [row for row in selected if detector_is_wrong(row)]
    corrected = 0
    false_corrections = 0
    for row in selected:
        c, f = reid_replacement_corrects(row, conf_threshold, margin_threshold)
        corrected += int(c)
        false_corrections += int(f)
    review_count = len(selected)
    return {
        "rule_text": rule_text,
        "review_count": review_count,
        "review_ratio": review_count / len(rows) if rows else 0.0,
        "selected_class_errors": len(selected_errors),
        "error_coverage": len(selected_errors) / len(class_errors) if class_errors else 0.0,
        "gate_precision": len(selected_errors) / review_count if review_count else 0.0,
        "corrected_errors": corrected,
        "false_corrections": false_corrections,
        "net_correct_gain": corrected - false_corrections,
    }


def search(args: argparse.Namespace) -> None:
    output = ensure_dir(args.output)
    rows = read_rows(args.predictions)
    predicates = build_predicates(rows)
    result_rows = []
    for name, mask in predicates:
        result_rows.append(evaluate_rule(rows, mask, name, args.reid_conf_threshold, args.reid_margin_threshold))
    for (name_a, mask_a), (name_b, mask_b) in combinations(predicates, 2):
        mask_or = [a or b for a, b in zip(mask_a, mask_b)]
        result_rows.append(evaluate_rule(rows, mask_or, f"({name_a}) OR ({name_b})", args.reid_conf_threshold, args.reid_margin_threshold))
    result_rows.sort(key=lambda r: (r["net_correct_gain"], r["error_coverage"], -r["review_ratio"]), reverse=True)
    for idx, row in enumerate(result_rows, start=1):
        row["rank"] = idx
    write_csv(output / "gate_rule_search.csv", result_rows)
    write_json(output / "best_rule.json", result_rows[0] if result_rows else {})


def main() -> None:
    parser = argparse.ArgumentParser(description="Search observable risk-gate rules.")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reid-conf-threshold", type=float, default=0.5)
    parser.add_argument("--reid-margin-threshold", type=float, default=0.2)
    args = parser.parse_args()
    search(args)


if __name__ == "__main__":
    main()
