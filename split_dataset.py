import random
import shutil
from pathlib import Path


def split_dataset(
    source_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """Split a class-organized dataset into train/val/test with stratified ratios."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Ratios must sum to 1.0")

    rng = random.Random(seed)
    splits = ("train", "val", "test")
    for split in splits:
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    totals = {split: 0 for split in splits}
    label_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir()])

    for label_dir in label_dirs:
        files = sorted([f for f in label_dir.iterdir() if f.is_file()])
        rng.shuffle(files)

        n = len(files)
        n_val = round(n * val_ratio)
        n_test = round(n * test_ratio)
        n_train = n - n_val - n_test

        split_files = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }

        for split, items in split_files.items():
            dest_label_dir = output_dir / split / label_dir.name
            dest_label_dir.mkdir(parents=True, exist_ok=True)
            for src_file in items:
                shutil.copy2(src_file, dest_label_dir / src_file.name)
            totals[split] += len(items)

    print(f"Total label classes: {len(label_dirs)}")
    for split in splits:
        print(f"{split}: {totals[split]} files")
    print(f"Grand total: {sum(totals.values())} files")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    split_dataset(
        source_dir=base_dir / "dataset_by_KimVu",
        output_dir=base_dir / "dataset_split",
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )
