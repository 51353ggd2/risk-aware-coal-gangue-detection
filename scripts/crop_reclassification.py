from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from common import ensure_dir, write_csv


CLASS_NAMES = ["coal", "gangue"]


def crop_with_padding(image: Image.Image, box_xyxy: list[float], padding_ratio: float) -> Image.Image:
    width, height = image.size
    x1, y1, x2, y2 = map(float, box_xyxy)
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    x1 = max(0, int(round(x1 - padding_ratio * box_w)))
    y1 = max(0, int(round(y1 - padding_ratio * box_h)))
    x2 = min(width, int(round(x2 + padding_ratio * box_w)))
    y2 = min(height, int(round(y2 + padding_ratio * box_h)))
    return image.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))


class DinoV2MlpClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int = 2):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden = int(self.backbone.config.hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            feats = out.pooler_output
        else:
            feats = out.last_hidden_state[:, 0]
        return self.classifier(feats)


def load_classifier(model_name: str, checkpoint: Path, device: str) -> tuple[AutoImageProcessor, DinoV2MlpClassifier]:
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = DinoV2MlpClassifier(model_name).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "classifier" in state:
        model.classifier.load_state_dict(state["classifier"], strict=False)
    elif isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"], strict=False)
    elif isinstance(state, dict):
        model.load_state_dict(state, strict=False)
    model.eval()
    return processor, model


def read_prediction_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def infer(args: argparse.Namespace) -> None:
    output = ensure_dir(args.output)
    crop_dir = ensure_dir(output / "crops" / args.padding_tag)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_classifier(args.model_name, args.checkpoint, device)
    rows = read_prediction_rows(args.matched_predictions)
    out_rows = []

    with torch.no_grad():
        for row in tqdm(rows, desc="reclassify"):
            image_path = Path(args.image_dir) / row["file_name"]
            image = Image.open(image_path).convert("RGB")
            box = [float(row[key]) for key in ["pred_x1", "pred_y1", "pred_x2", "pred_y2"]]
            crop = crop_with_padding(image, box, args.padding)
            crop_name = f'{Path(row["file_name"]).stem}_{row.get("row_index", len(out_rows)):06d}_{args.padding_tag}.jpg'
            crop_path = crop_dir / crop_name
            if args.save_crops:
                crop.save(crop_path, quality=95)
            inputs = processor(images=crop, return_tensors="pt").to(device)
            logits = model(**inputs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_id = int(probs.argmax())
            confidence = float(probs[pred_id])
            margin = float(abs(probs[0] - probs[1]))
            out = dict(row)
            out.update(
                {
                    "padding_ratio": args.padding,
                    "padding_tag": args.padding_tag,
                    "reid_pred_class": pred_id,
                    "reid_pred_name": CLASS_NAMES[pred_id],
                    "p_reid_coal": float(probs[0]),
                    "p_reid_gangue": float(probs[1]),
                    "reid_confidence": confidence,
                    "reid_margin": margin,
                    "crop_file_name": crop_name if args.save_crops else "",
                }
            )
            out_rows.append(out)

    write_csv(output / f"reid_predictions_{args.padding_tag}.csv", out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run predicted-box crop reclassification with a DINOv2-based classifier.")
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--matched-predictions", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-name", default="facebook/dinov2-large")
    parser.add_argument("--padding", type=float, default=0.2)
    parser.add_argument("--padding-tag", default="pad_20")
    parser.add_argument("--device", default="")
    parser.add_argument("--save-crops", action="store_true")
    args = parser.parse_args()
    infer(args)


if __name__ == "__main__":
    main()
