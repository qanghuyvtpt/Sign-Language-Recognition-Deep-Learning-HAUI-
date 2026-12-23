import csv
import os
import shutil
from collections import Counter
from pathlib import Path


def sanitize_folder_name(name: str) -> str:
    """Ensure label name is safe as a Windows directory name."""
    invalid_chars = '<>:"/\\|?*'
    cleaned = name.strip()
    for ch in invalid_chars:
        cleaned = cleaned.replace(ch, "_")
    return cleaned


def organize_dataset_by_label(
    source_dir: Path,
    csv_path: Path,
    output_dir: Path,
) -> None:
    """Copy videos from source_dir into output_dir/<label>/<video_name> using csv_path."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = []
    label_counts: Counter[str] = Counter()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_name = row["video_name"].strip()
            label = sanitize_folder_name(row["label"])

            src_file = source_dir / video_name
            if not src_file.is_file():
                missing.append(video_name)
                continue

            dest_label_dir = output_dir / label
            dest_label_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_label_dir / video_name

            shutil.copy2(src_file, dest_file)
            copied += 1
            label_counts[label] += 1

    print(f"Copied files: {copied}")
    print(f"Total label folders: {len(label_counts)}")
    print(f"Missing files: {len(missing)}")
    if missing:
        print("Sample missing:", missing[:10])


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    organize_dataset_by_label(
        source_dir=base_dir / "dataset",
        csv_path=base_dir / "annotations.csv",
        output_dir=base_dir / "dataset_by_label",
    )
