# train_resnet50_cifar10.py
from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from datetime import datetime


# common settings and utilities
# ----------------------------
@dataclasses.dataclass
class TrainingConfig:
    name: str
    seed: int = 1337
    epochs: int = 80
    batch_size: int = 128
    base_lr: float = 0.1
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    mixup_alpha: float = 0.0
    use_imagenet_weights: bool = True
    freeze_backbone: bool = False
    augment_fn: Optional[Callable[[tf.data.Dataset], tf.data.Dataset]] = None
    output_dir: Path = Path("trained_models")

    def save_path(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir / f"{self.name}.h5"


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def cosine_lr_schedule(initial_lr: float, steps_per_epoch: int, epochs: int) -> tf.keras.optimizers.schedules.LearningRateSchedule:
    return tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=initial_lr,
        decay_steps=steps_per_epoch * epochs,
        alpha=0.001,
    )


# Data module
# ----------------------------
class Cifar10DataModule:
    def __init__(self, batch_size: int, shuffle: bool = True, augment: Optional[Callable[[tf.data.Dataset], tf.data.Dataset]] = None):
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        self.x_train = x_train.astype("float32") / 255.0
        self.y_train = y_train.squeeze().astype("int32")
        self.x_test = x_test.astype("float32") / 255.0
        self.y_test = y_test.squeeze().astype("int32")

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment

    def train_dataset(self) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices((self.x_train, self.y_train))
        if self.shuffle:
            ds = ds.shuffle(buffer_size=len(self.x_train), reshuffle_each_iteration=True)
        ds = ds.batch(self.batch_size)
        ds = ds.map(lambda x, y: (tf.image.resize(x, (32, 32)), y), num_parallel_calls=tf.data.AUTOTUNE)
        if self.augment:
            ds = self.augment(ds)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    def val_dataset(self) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices((self.x_test, self.y_test))
        ds = ds.batch(self.batch_size)
        ds = ds.map(lambda x, y: (tf.image.resize(x, (32, 32)), y), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)


# Data augmentation functions
# ----------------------------
def light_augmentation(ds: tf.data.Dataset) -> tf.data.Dataset:
    """simple flip and brightness adjustment"""
    def aug(x, y):
        x = tf.image.random_flip_left_right(x)
        x = tf.image.random_brightness(x, 0.1)
        return x, y
    return ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)


def heavy_augmentation_with_mixup(alpha: float) -> Callable[[tf.data.Dataset], tf.data.Dataset]:
    """heavy augmentation + mixup"""
    def augment(ds: tf.data.Dataset) -> tf.data.Dataset:
        def aug(x, y):
            # basic augmentation
            x = tf.image.random_flip_left_right(x)
            x = tf.image.random_crop(tf.pad(x, [[0, 0], [4, 4], [4, 4], [0, 0]]), size=[tf.shape(x)[0], 32, 32, 3])
            x = tf.image.random_brightness(x, 0.2)
            y = tf.one_hot(y, 10)

            # apply mixup
            batch_size = tf.shape(x)[0]
            lam = tfp.distributions.Beta(alpha, alpha).sample([batch_size])
            lam_x = tf.reshape(lam, [-1, 1, 1, 1])
            lam_y = tf.reshape(lam, [-1, 1])
            index = tf.random.shuffle(tf.range(batch_size))
            mixed_x = x * lam_x + tf.gather(x, index) * (1 - lam_x)
            mixed_y = y * lam_y + tf.gather(y, index) * (1 - lam_y)
            return mixed_x, mixed_y

        return ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)

    return augment


# Model builder
# ----------------------------
class ResNetBuilder:
    def __init__(self, config: TrainingConfig):
        self.config = config

    def build(self) -> tf.keras.Model:
        base = tf.keras.applications.ResNet50(
            include_top=False,
            weights="imagenet" if self.config.use_imagenet_weights else None,
            input_shape=(32, 32, 3),
            pooling="avg",
        )
        inputs = tf.keras.Input(shape=(32, 32, 3))
        x = base(inputs, training=not self.config.freeze_backbone)
        outputs = tf.keras.layers.Dense(
            10,
            activation="softmax",
            kernel_regularizer=tf.keras.regularizers.l2(self.config.weight_decay),
            name="predictions",
        )(x)
        model = tf.keras.Model(inputs, outputs)

        if self.config.freeze_backbone:
            base.trainable = False

        return model


# Trainer
# ----------------------------
class Trainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        set_global_seed(config.seed)

        self.data = Cifar10DataModule(
            batch_size=config.batch_size,
            augment=config.augment_fn,
        )
        self.steps_per_epoch = int(np.ceil(len(self.data.x_train) / config.batch_size))

        self.model = ResNetBuilder(config).build()

        lr_schedule = cosine_lr_schedule(config.base_lr, self.steps_per_epoch, config.epochs)
        optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)

        self.model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=config.label_smoothing),
            metrics=["accuracy"],
        )

    def train(self) -> tf.keras.callbacks.History:
        train_ds = self.data.train_dataset()
        if self.config.mixup_alpha <= 0.0:
            train_ds = train_ds.map(
                lambda x, y: (x, tf.one_hot(y, 10)),
                num_parallel_calls=tf.data.AUTOTUNE,
            )

        val_ds = self.data.val_dataset()
        val_ds = val_ds.map(lambda x, y: (x, tf.one_hot(y, 10)), num_parallel_calls=tf.data.AUTOTUNE)


        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.config.save_path()),
                monitor="val_accuracy",
                save_best_only=True,
                save_weights_only=False,
            )
        ]

        return self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            callbacks=callbacks,
        )


# Preset configuration
# ----------------------------
def build_presets() -> Dict[str, TrainingConfig]:
    return {
        "resnet50_light": TrainingConfig(
            name="resnet50_light",
            seed=1337,
            epochs=80,
            batch_size=512,
            base_lr=0.1,
            weight_decay=5e-4,
            label_smoothing=0.0,
            mixup_alpha=0.0,
            use_imagenet_weights=True,
            freeze_backbone=False,
            augment_fn=light_augmentation,
        ),
        "resnet50_heavy": TrainingConfig(
            name="resnet50_heavy",
            seed=2025,
            epochs=100,
            batch_size=512,
            base_lr=0.2,
            weight_decay=1e-4,
            label_smoothing=0.1,
            mixup_alpha=0.2,
            use_imagenet_weights=True,
            freeze_backbone=False,
            augment_fn=heavy_augmentation_with_mixup(alpha=0.2),
        ),
        "resnet50_scratch": TrainingConfig(
            name="resnet50_scratch",
            seed=777,
            epochs=120,
            batch_size=512,
            base_lr=0.4,
            weight_decay=5e-4,
            label_smoothing=0.05,
            mixup_alpha=0.0,
            use_imagenet_weights=False,
            freeze_backbone=False,
            augment_fn=light_augmentation,
        ),
    }


# Entry point
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Train CIFAR-10 ResNet50 variants")
    parser.add_argument("--preset", default="resnet50_light", choices=["resnet50_light","resnet50_heavy","resnet50_scratch"])
    parser.add_argument("--epochs", type=int, default=None, help="override the epochs of the default preset")
    parser.add_argument("--output-dir", type=Path, default=None, help="change the model save path")
    args = parser.parse_args()

    presets = build_presets()
    config = presets[args.preset]

    if args.epochs is not None:
        config.epochs = args.epochs
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    print(f"[INFO] start training with {config.name} setting")
    print(dataclasses.asdict(config))

    trainer = Trainer(config)
    history = trainer.train()

    print(f"[DONE] the optimal weights are saved in {config.save_path()}")
    print("final val_accuracy:", history.history["val_accuracy"][-1])


if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main()