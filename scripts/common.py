from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


CLASS_NAMES = ["coal", "gangue"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_images(image_dir: str | Path) -> list[Path]:
    image_dir = Path(image_dir)
    return sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def yolo_label_path(image_path: Path, dataset_root: Path) -> Path:
    rel = image_path.relative_to(dataset_root)
    parts = list(rel.parts)
    try:
        idx = parts.index("images")
        parts[idx] = "labels"
    except ValueError:
        raise ValueError(f"Image path is not under an images directory: {image_path}")
    return dataset_root.joinpath(*parts).with_suffix(".txt")


def read_yolo_labels(label_path: str | Path) -> list[dict]:
    label_path = Path(label_path)
    rows = []
    if not label_path.exists():
        return rows
    for line_index, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            rows.append({"line": line_index, "error": "invalid_column_count", "raw": raw})
            continue
        try:
            class_id = int(float(parts[0]))
            x_center, y_center, width, height = map(float, parts[1:])
        except ValueError:
            rows.append({"line": line_index, "error": "non_numeric_value", "raw": raw})
            continue
        rows.append(
            {
                "line": line_index,
                "class_id": class_id,
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
            }
        )
    return rows


def yolo_to_xyxy(label: dict, image_width: int, image_height: int) -> np.ndarray:
    x = float(label["x_center"]) * image_width
    y = float(label["y_center"]) * image_height
    w = float(label["width"]) * image_width
    h = float(label["height"]) * image_height
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=float)


def xyxy_to_coco(box: Iterable[float]) -> list[float]:
    x1, y1, x2, y2 = map(float, box)
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def coco_to_xyxy(box: Iterable[float]) -> np.ndarray:
    x, y, w, h = map(float, box)
    return np.array([x, y, x + w, y + h], dtype=float)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_iom(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = min(area_a, area_b)
    return inter / denom if denom > 0 else 0.0


def md5_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def open_image_size(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size
