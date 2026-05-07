from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import ensure_directory, save_json

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception as exc:  # pragma: no cover - handled at runtime
    tf = None
    keras = None
    layers = None
    TENSORFLOW_IMPORT_ERROR = exc
else:
    TENSORFLOW_IMPORT_ERROR = None


DEFAULT_MODEL_PATH = PROJECT_ROOT / "model" / "resunet.h5"
DEFAULT_META_PATH = PROJECT_ROOT / "model" / "resunet.meta.json"
DEFAULT_NEGATIVE_DIR = PROJECT_ROOT / "dataset" / "Negative"
SequenceBase = object if keras is None else keras.utils.Sequence


def residual_block(inputs, filters: int, stride: int = 1, name: str = "res"):
    shortcut = inputs

    x = layers.Conv2D(
        filters,
        kernel_size=3,
        strides=stride,
        padding="same",
        use_bias=False,
        name=f"{name}_conv1",
    )(inputs)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)

    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name=f"{name}_conv2",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)

    if stride != 1 or inputs.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters,
            kernel_size=1,
            strides=stride,
            padding="same",
            use_bias=False,
            name=f"{name}_shortcut_conv",
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_shortcut_bn")(shortcut)

    x = layers.Add(name=f"{name}_add")([x, shortcut])
    return layers.Activation("relu", name=f"{name}_relu2")(x)


def encoder_block(inputs, filters: int, name: str):
    x = residual_block(inputs, filters=filters, name=f"{name}_res")
    pooled = layers.MaxPooling2D(pool_size=2, name=f"{name}_pool")(x)
    return x, pooled


def decoder_block(inputs, skip, filters: int, name: str):
    x = layers.UpSampling2D(size=2, interpolation="bilinear", name=f"{name}_up")(inputs)
    x = layers.Concatenate(name=f"{name}_concat")([x, skip])
    x = residual_block(x, filters=filters, name=f"{name}_res1")
    return residual_block(x, filters=filters, name=f"{name}_res2")


def build_resunet(input_shape: tuple[int, int, int] = (256, 256, 3), base_filters: int = 16):
    if keras is None:
        raise RuntimeError(f"TensorFlow is required to build ResU-Net: {TENSORFLOW_IMPORT_ERROR}")

    inputs = keras.Input(shape=input_shape, name="input_image")

    skip1, x = encoder_block(inputs, base_filters, "enc1")
    skip2, x = encoder_block(x, base_filters * 2, "enc2")
    skip3, x = encoder_block(x, base_filters * 4, "enc3")
    skip4, x = encoder_block(x, base_filters * 8, "enc4")

    x = residual_block(x, filters=base_filters * 16, name="bridge1")
    x = residual_block(x, filters=base_filters * 16, name="bridge2")

    x = decoder_block(x, skip4, base_filters * 8, "dec1")
    x = decoder_block(x, skip3, base_filters * 4, "dec2")
    x = decoder_block(x, skip2, base_filters * 2, "dec3")
    x = decoder_block(x, skip1, base_filters, "dec4")

    outputs = layers.Conv2D(1, kernel_size=1, activation="sigmoid", name="crack_mask")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="resunet_crack_segmentation")


def dice_coefficient(y_true, y_pred, smooth: float = 1.0):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def bce_dice_loss(y_true, y_pred):
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + (1.0 - dice_coefficient(y_true, y_pred))


def _collect_backgrounds(max_images: int = 200) -> list[Path]:
    if not DEFAULT_NEGATIVE_DIR.exists():
        return []

    candidates = sorted(DEFAULT_NEGATIVE_DIR.glob("*"))
    return [path for path in candidates if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}][:max_images]


def _load_background(image_paths: list[Path], rng: random.Random, size: int = 256) -> np.ndarray:
    if image_paths:
        candidate = str(rng.choice(image_paths))
        image = cv2.imread(candidate, cv2.IMREAD_COLOR)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            return image

    base = np.full((size, size, 3), rng.randint(185, 225), dtype=np.uint8)
    noise = rng.normalvariate(0, 1)
    texture = np.random.normal(loc=0.0, scale=22.0 + abs(noise) * 6.0, size=(size, size, 3))
    image = np.clip(base.astype(np.float32) + texture, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(image, (0, 0), sigmaX=1.4)


def _draw_polyline(mask: np.ndarray, points: list[tuple[int, int]], thickness: int) -> None:
    cv2.polylines(mask, [np.array(points, dtype=np.int32)], isClosed=False, color=255, thickness=thickness)


def _generate_crack_mask(size: int, rng: random.Random) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    crack_count = rng.randint(1, 3)

    for _ in range(crack_count):
        point_count = rng.randint(4, 7)
        start_x = rng.randint(int(size * 0.05), int(size * 0.25))
        start_y = rng.randint(int(size * 0.1), int(size * 0.9))
        points = [(start_x, start_y)]

        heading = rng.uniform(-math.pi / 8, math.pi / 8)
        for _ in range(point_count - 1):
            step = rng.randint(size // 10, size // 4)
            heading += rng.uniform(-0.55, 0.55)
            last_x, last_y = points[-1]
            next_x = int(np.clip(last_x + math.cos(heading) * step, 0, size - 1))
            next_y = int(np.clip(last_y + math.sin(heading) * step, 0, size - 1))
            points.append((next_x, next_y))

        thickness = rng.randint(1, 3)
        _draw_polyline(mask, points, thickness)

        branch_count = rng.randint(0, 2)
        for _ in range(branch_count):
            branch_anchor = rng.choice(points[1:-1])
            branch_heading = heading + rng.uniform(-1.35, 1.35)
            branch_points = [branch_anchor]
            for _ in range(rng.randint(2, 4)):
                step = rng.randint(size // 14, size // 8)
                last_x, last_y = branch_points[-1]
                branch_heading += rng.uniform(-0.5, 0.5)
                next_x = int(np.clip(last_x + math.cos(branch_heading) * step, 0, size - 1))
                next_y = int(np.clip(last_y + math.sin(branch_heading) * step, 0, size - 1))
                branch_points.append((next_x, next_y))
            _draw_polyline(mask, branch_points, max(1, thickness - 1))

    if rng.random() > 0.4:
        blur_radius = rng.uniform(0.2, 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur_radius)

    return (mask > 35).astype(np.uint8) * 255


def create_synthetic_sample(size: int, image_paths: list[Path], rng: random.Random):
    background = _load_background(image_paths, rng, size=size).astype(np.float32)
    crack_mask = _generate_crack_mask(size, rng)
    mask_float = crack_mask.astype(np.float32) / 255.0

    shadow = cv2.GaussianBlur(mask_float, (0, 0), sigmaX=rng.uniform(1.0, 2.4))
    shadow = shadow[..., None]

    darken_strength = rng.uniform(0.45, 0.72)
    image = background * (1.0 - shadow * darken_strength)

    noise = np.random.normal(loc=0.0, scale=rng.uniform(2.0, 7.0), size=image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)

    if rng.random() > 0.5:
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=rng.uniform(0.4, 1.1))

    return image.astype(np.float32) / 255.0, mask_float[..., None]


class SyntheticCrackSequence(SequenceBase):  # type: ignore[misc]
    def __init__(
        self,
        batch_size: int,
        steps_per_epoch: int,
        seed: int,
        image_size: int = 256,
    ):
        if keras is not None:
            super().__init__()
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.image_size = image_size
        self.image_paths = _collect_backgrounds()
        self.rng = random.Random(seed)

    def __len__(self):
        return self.steps_per_epoch

    def __getitem__(self, index: int):
        images = np.zeros((self.batch_size, self.image_size, self.image_size, 3), dtype=np.float32)
        masks = np.zeros((self.batch_size, self.image_size, self.image_size, 1), dtype=np.float32)

        for batch_index in range(self.batch_size):
            image, mask = create_synthetic_sample(
                size=self.image_size,
                image_paths=self.image_paths,
                rng=self.rng,
            )
            images[batch_index] = image
            masks[batch_index] = mask

        return images, masks


def save_resunet_skeleton(
    save_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_META_PATH,
) -> Path:
    if keras is None:
        raise RuntimeError(f"TensorFlow is required to create a model file: {TENSORFLOW_IMPORT_ERROR}")

    save_path = Path(save_path)
    ensure_directory(save_path.parent)
    model = build_resunet()
    model.save(save_path, include_optimizer=False)
    save_json(
        metadata_path,
        {
            "status": "skeleton",
            "source": "auto-generated architecture only",
            "notes": "Generated to keep the API bootable. Run model/resunet_builder.py for demo training.",
        },
    )
    return save_path


def build_and_save_demo_model(
    save_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_META_PATH,
    epochs: int = 2,
    steps_per_epoch: int = 24,
    validation_steps: int = 6,
    batch_size: int = 4,
    seed: int = 42,
) -> Path:
    if keras is None:
        raise RuntimeError(f"TensorFlow is required to train ResU-Net: {TENSORFLOW_IMPORT_ERROR}")

    model = build_resunet()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=bce_dice_loss,
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            dice_coefficient,
        ],
    )

    train_data = SyntheticCrackSequence(
        batch_size=batch_size,
        steps_per_epoch=steps_per_epoch,
        seed=seed,
    )
    validation_data = SyntheticCrackSequence(
        batch_size=batch_size,
        steps_per_epoch=validation_steps,
        seed=seed + 7,
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        )
    ]

    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    save_path = Path(save_path)
    ensure_directory(save_path.parent)
    model.save(save_path, include_optimizer=False)
    save_json(
        metadata_path,
        {
            "status": "demo-trained",
            "source": "synthetic crack bootstrap",
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "validation_steps": validation_steps,
            "batch_size": batch_size,
        },
    )
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a ResU-Net model for crack segmentation.")
    parser.add_argument("--save-path", default=str(DEFAULT_MODEL_PATH), help="Where to save the .h5 model")
    parser.add_argument(
        "--mode",
        choices=["skeleton", "demo-train"],
        default="demo-train",
        help="Create an empty model file or run short synthetic training first",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs for demo-train mode")
    parser.add_argument("--steps", type=int, default=24, help="Steps per epoch for demo-train mode")
    parser.add_argument("--val-steps", type=int, default=6, help="Validation steps for demo-train mode")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for demo-train mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_path = Path(args.save_path)

    if args.mode == "skeleton":
        output = save_resunet_skeleton(save_path=save_path)
    else:
        output = build_and_save_demo_model(
            save_path=save_path,
            epochs=args.epochs,
            steps_per_epoch=args.steps,
            validation_steps=args.val_steps,
            batch_size=args.batch_size,
        )

    print(f"ResU-Net artifact saved to {output}")


if __name__ == "__main__":
    main()
