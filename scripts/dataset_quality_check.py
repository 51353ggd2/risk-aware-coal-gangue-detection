from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from common import CLASS_NAMES, ensure_dir, list_images, md5_file, read_yolo_labels, write_csv, write_json, yolo_label_path


def check_dataset(dataset: Path, output: Path, with_md5: bool = True) -> None:
    output = ensure_dir(output)
    split_rows = []
    issue_rows = []
    inventory_rows = []
    hash_to_images: dict[str, list[str]] = defaultdict(list)

    for split in ["train", "valid", "test"]:
        image_dir = dataset / split / "images"
        images = list_images(image_dir)
        object_count = 0
        class_counter = Counter()
        missing_labels = 0

        for image_path in images:
            label_path = yolo_label_path(image_path, dataset)
            labels = read_yolo_labels(label_path)
            valid_objects = 0
            if not label_path.exists():
                missing_labels += 1
                issue_rows.append({"split": split, "image": image_path.name, "issue": "missing_label_file"})

            for label in labels:
                if "error" in label:
                    issue_rows.append({"split": split, "image": image_path.name, "issue": label["error"], "line": label["line"]})
                    continue
                cid = int(label["class_id"])
                if cid < 0 or cid >= len(CLASS_NAMES):
                    issue_rows.append({"split": split, "image": image_path.name, "issue": "invalid_class_id", "class_id": cid})
                    continue
                for key in ["x_center", "y_center", "width", "height"]:
                    value = float(label[key])
                    if value < 0 or value > 1:
                        issue_rows.append({"split": split, "image": image_path.name, "issue": f"{key}_outside_0_1", "value": value})
                if float(label["width"]) <= 0 or float(label["height"]) <= 0:
                    issue_rows.append({"split": split, "image": image_path.name, "issue": "non_positive_box_size"})
                    continue
                valid_objects += 1
                class_counter[cid] += 1

            object_count += valid_objects
            file_md5 = md5_file(image_path) if with_md5 else ""
            if file_md5:
                hash_to_images[file_md5].append(str(image_path.relative_to(dataset)))
            inventory_rows.append(
                {
                    "split": split,
                    "image": image_path.name,
                    "label_file": label_path.name,
                    "objects": valid_objects,
                    "md5": file_md5,
                }
            )

        split_rows.append(
            {
                "split": split,
                "images": len(images),
                "objects": object_count,
                "objects_per_image": object_count / len(images) if images else 0,
                "coal_objects": class_counter[0],
                "gangue_objects": class_counter[1],
                "missing_label_files": missing_labels,
            }
        )

    duplicate_rows = []
    for digest, names in sorted(hash_to_images.items()):
        if len(names) > 1:
            duplicate_rows.append({"md5": digest, "count": len(names), "files": "|".join(names)})

    write_csv(output / "split_statistics.csv", split_rows)
    write_csv(output / "label_issues.csv", issue_rows)
    write_csv(output / "image_inventory.csv", inventory_rows)
    write_csv(output / "duplicate_images.csv", duplicate_rows)
    write_json(
        output / "summary.json",
        {
            "class_names": CLASS_NAMES,
            "splits": split_rows,
            "issue_count": len(issue_rows),
            "duplicate_group_count": len(duplicate_rows),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a YOLO-style coal-gangue dataset.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--skip-md5", action="store_true")
    args = parser.parse_args()
    check_dataset(args.dataset, args.output, with_md5=not args.skip_md5)


if __name__ == "__main__":
    main()
