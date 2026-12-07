import tempfile
import unittest
from pathlib import Path

from PIL import Image

from data_utils import (
    scan_dataset,
    split_dataset,
    validate_external_dataset,
)


class DatasetTests(unittest.TestCase):
    def _create_image(self, path: Path, color: tuple[int, int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 40), color).save(path)

    def test_split_is_stratified_and_never_separates_duplicate_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for label_index, label in enumerate(("healthy", "rust", "blight")):
                for image_index in range(10):
                    color = (
                        (label_index * 70 + image_index * 7) % 256,
                        (image_index * 13 + 1) % 256,
                        (label_index * 41 + image_index * 3) % 256,
                    )
                    path = root / label / f"{image_index}.png"
                    self._create_image(path, color)
                    if image_index == 0:
                        self._create_image(root / label / "duplicate.png", color)

            records = scan_dataset(root)
            first = split_dataset(records, seed=7)
            second = split_dataset(records, seed=7)

            self.assertEqual(
                [[record.path for record in split] for split in first],
                [[record.path for record in split] for split in second],
            )
            group_splits = [
                {record.group for record in split}
                for split in first
            ]
            self.assertFalse(group_splits[0] & group_splits[1])
            self.assertFalse(group_splits[0] & group_splits[2])
            self.assertFalse(group_splits[1] & group_splits[2])
            for split in first:
                self.assertEqual(
                    {record.label for record in split},
                    {"healthy", "rust", "blight"},
                )

    def test_identical_image_with_conflicting_labels_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image = root / "healthy" / "leaf.png"
            self._create_image(image, (12, 34, 56))
            self._create_image(root / "rust" / "copy.png", (12, 34, 56))

            with self.assertRaisesRegex(ValueError, "different classes"):
                scan_dataset(root)

    def test_missing_dataset_path_fails_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing"
            with self.assertRaises(FileNotFoundError):
                scan_dataset(missing)

    def test_external_evaluation_rejects_training_overlap_and_unknown_classes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._create_image(root / "training" / "healthy" / "train.png", (10, 20, 30))
            self._create_image(root / "field" / "healthy" / "duplicate.png", (10, 20, 30))
            self._create_image(root / "field" / "rust" / "external.png", (40, 50, 60))
            training = scan_dataset(root / "training")
            external = scan_dataset(root / "field")

            with self.assertRaisesRegex(ValueError, "already present"):
                validate_external_dataset(training, external, {"healthy", "rust"})
            validate_external_dataset([], external, {"healthy", "rust"})
            with self.assertRaisesRegex(ValueError, "absent from training"):
                validate_external_dataset([], external, {"healthy"})


if __name__ == "__main__":
    unittest.main()
