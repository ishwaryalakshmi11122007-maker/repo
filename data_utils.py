from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str
    group: str


def _image_fingerprint(path: Path) -> str:
    with Image.open(path) as image:
        normalized = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
        return hashlib.sha256(normalized.tobytes()).hexdigest()


def scan_dataset(root: str | Path) -> list[ImageRecord]:
    """Read class-folder images and group identical normalized image content."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    records: list[ImageRecord] = []
    corrupt: list[Path] = []
    labels = [path for path in sorted(root.iterdir()) if path.is_dir()]

    for label_dir in labels:
        for path in sorted(label_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                group = _image_fingerprint(path)
            except (OSError, UnidentifiedImageError):
                corrupt.append(path)
                continue
            records.append(ImageRecord(path=path, label=label_dir.name, group=group))

    if corrupt:
        print(
            f"Warning: skipped {len(corrupt)} unreadable image(s); first: {corrupt[0]}",
            file=sys.stderr,
        )
    if not records:
        raise ValueError(f"No readable images found in class folders under {root}")

    group_labels: dict[str, set[str]] = defaultdict(set)
    for record in records:
        group_labels[record.group].add(record.label)
    conflicts = [group for group, group_set in group_labels.items() if len(group_set) > 1]
    if conflicts:
        raise ValueError(
            f"Found {len(conflicts)} identical image group(s) assigned to different classes. "
            "Resolve the mislabeled/duplicate images before training."
        )

    return records


def split_dataset(
    records: list[ImageRecord], seed: int = 42
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    """Create reproducible 70/15/15 splits without placing duplicate groups across splits."""
    group_to_label: dict[str, str] = {}
    grouped_records: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        previous = group_to_label.setdefault(record.group, record.label)
        if previous != record.label:
            raise ValueError(f"Image group {record.group} has conflicting class labels.")
        grouped_records[record.group].append(record)

    groups_by_label: dict[str, int] = defaultdict(int)
    for label in group_to_label.values():
        groups_by_label[label] += 1
    too_small = {label: count for label, count in groups_by_label.items() if count < 5}
    if too_small:
        raise ValueError(
            "Each class needs at least 5 unique image groups for a stratified "
            f"train/validation/test split; found: {too_small}"
        )

    groups = sorted(group_to_label)
    labels = [group_to_label[group] for group in groups]
    train_groups, holdout_groups = train_test_split(
        groups,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    holdout_labels = [group_to_label[group] for group in holdout_groups]
    val_groups, test_groups = train_test_split(
        holdout_groups,
        test_size=0.50,
        random_state=seed,
        stratify=holdout_labels,
    )

    def expand(selected_groups: list[str]) -> list[ImageRecord]:
        return [
            record
            for group in sorted(selected_groups)
            for record in grouped_records[group]
        ]

    return expand(train_groups), expand(val_groups), expand(test_groups)


def validate_external_dataset(
    training_records: list[ImageRecord],
    external_records: list[ImageRecord],
    known_labels: set[str],
) -> None:
    """Reject external evaluation data that overlaps training or uses unknown labels."""
    training_groups = {record.group for record in training_records}
    external_groups = {record.group for record in external_records}
    overlap = training_groups & external_groups
    if overlap:
        raise ValueError(
            f"External evaluation data contains {len(overlap)} image group(s) "
            "already present in the original dataset."
        )

    unknown_labels = {record.label for record in external_records} - known_labels
    if unknown_labels:
        raise ValueError(
            "External evaluation data contains class folders absent from training: "
            f"{sorted(unknown_labels)}"
        )
