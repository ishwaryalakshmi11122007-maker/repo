from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras
from tensorflow.keras import layers

from data_utils import (
    ImageRecord,
    scan_dataset,
    split_dataset,
    validate_external_dataset,
)


def _dataset(
    records: list[ImageRecord],
    label_to_index: dict[str, int],
    image_size: int,
    batch_size: int,
    training: bool = False,
) -> tf.data.Dataset:
    paths = [str(record.path) for record in records]
    labels = [label_to_index[record.label] for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(records), seed=42, reshuffle_each_iteration=True
        )

    def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [image_size, image_size])
        return tf.cast(image, tf.float32), label

    return (
        dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def _build_model(
    num_classes: int, image_size: int, use_imagenet_weights: bool
) -> keras.Model:
    inputs = keras.Input(shape=(image_size, image_size, 3), name="leaf_image")
    augmented = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )(inputs)
    preprocessed = keras.applications.mobilenet_v2.preprocess_input(augmented)
    backbone = keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet" if use_imagenet_weights else None,
    )
    backbone.trainable = False
    features = backbone(preprocessed, training=False)
    features = layers.GlobalAveragePooling2D()(features)
    features = layers.Dropout(0.3)(features)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(features)
    model = keras.Model(inputs, outputs, name="plant_disease_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(args: argparse.Namespace) -> dict[str, object]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    records = scan_dataset(args.data_dir)
    train_records, val_records, test_records = split_dataset(records, seed=args.seed)
    class_names = sorted({record.label for record in records})
    label_to_index = {name: index for index, name in enumerate(class_names)}
    train_ds = _dataset(
        train_records, label_to_index, args.image_size, args.batch_size, training=True
    )
    val_ds = _dataset(val_records, label_to_index, args.image_size, args.batch_size)
    test_ds = _dataset(test_records, label_to_index, args.image_size, args.batch_size)

    counts = Counter(record.label for record in train_records)
    class_weight = {
        label_to_index[label]: len(train_records) / (len(class_names) * count)
        for label, count in counts.items()
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "plant_disease.keras"
    model = _build_model(
        len(class_names), args.image_size, use_imagenet_weights=not args.no_pretrained
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1
        ),
    ]

    started = time.monotonic()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )
    train_seconds = time.monotonic() - started

    # Evaluate the checkpoint selected only by validation loss.
    best_model = keras.models.load_model(model_path)
    probabilities = best_model.predict(test_ds, verbose=1)
    y_true = np.asarray([label_to_index[row.label] for row in test_records])
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics: dict[str, object] = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "train_images": len(train_records),
        "validation_images": len(val_records),
        "test_images": len(test_records),
        "unique_image_groups": len({record.group for record in records}),
        "training_seconds": train_seconds,
    }

    (output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "image_size": args.image_size,
                "class_names": class_names,
                "seed": args.seed,
                "split": "70/15/15 stratified by class and grouped by normalized image content",
                "backbone": "MobileNetV2",
                "pretrained": not args.no_pretrained,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history.history.keys())
        writer.writeheader()
        writer.writerows(
            {
                name: values[epoch]
                for name, values in history.history.items()
            }
            for epoch in range(len(history.epoch))
        )
    np.savetxt(
        output_dir / "confusion_matrix.csv",
        confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))),
        delimiter=",",
        fmt="%d",
    )

    if args.external_data_dir is not None:
        external_records = scan_dataset(args.external_data_dir)
        validate_external_dataset(records, external_records, set(class_names))
        external_ds = _dataset(
            external_records, label_to_index, args.image_size, args.batch_size
        )
        external_probabilities = best_model.predict(external_ds, verbose=1)
        external_true = np.asarray(
            [label_to_index[record.label] for record in external_records]
        )
        external_pred = external_probabilities.argmax(axis=1)
        present_labels = sorted(set(external_true.tolist()))
        present_names = [class_names[index] for index in present_labels]
        external_report = classification_report(
            external_true,
            external_pred,
            labels=present_labels,
            target_names=present_names,
            output_dict=True,
            zero_division=0,
        )
        external_metrics = {
            "images": len(external_records),
            "classes_evaluated": present_names,
            "accuracy": float(accuracy_score(external_true, external_pred)),
            "macro_f1": float(
                f1_score(
                    external_true,
                    external_pred,
                    labels=present_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    external_true,
                    external_pred,
                    labels=present_labels,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }
        (output_dir / "external_field_metrics.json").write_text(
            json.dumps(external_metrics, indent=2), encoding="utf-8"
        )
        (output_dir / "external_field_classification_report.json").write_text(
            json.dumps(external_report, indent=2), encoding="utf-8"
        )
        np.savetxt(
            output_dir / "external_field_confusion_matrix.csv",
            confusion_matrix(
                external_true, external_pred, labels=present_labels
            ),
            delimiter=",",
            fmt="%d",
        )
        print("Independent field-set evaluation:")
        print(json.dumps(external_metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    print(f"Saved best model and evaluation artifacts to {output_dir.resolve()}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a leaf-disease classifier from class folders."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Dataset root containing one subfolder per class.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--external-data-dir",
        type=Path,
        help=(
            "Optional independent field-photo dataset, with subfolders matching "
            "training class names exactly."
        ),
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize MobileNetV2 randomly instead of downloading ImageNet weights.",
    )
    args = parser.parse_args()
    if args.image_size < 32 or args.batch_size < 1 or args.epochs < 1:
        parser.error("--image-size must be >=32, and batch size/epochs must be positive.")
    return args


if __name__ == "__main__":
    train(parse_args())
