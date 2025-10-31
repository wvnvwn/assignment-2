from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

from .config import DeepXploreSettings


def _compute_cifar10_stats() -> Tuple[np.ndarray, np.ndarray]:
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
    return mean, std


class Cifar10DataModule:
    """Utility class for serving CIFAR-10 data to DeepXplore."""

    def __init__(
        self,
        settings: DeepXploreSettings,
        normalize: bool = True,
        standardize: bool = False,
        data_dir: Optional[str] = None,
    ) -> None:
        self.settings = settings
        self.normalize = normalize
        self.standardize = standardize
        self.data_dir = data_dir
        self.mean, self.std = _compute_cifar10_stats()
        self._load_dataset()

    def _load_dataset(self) -> None:
        if self.data_dir:
            path = tf.keras.utils.get_file(
                "cifar-10-batches-py",
                origin="https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
                cache_subdir=self.data_dir,
                extract=True,
            )
            # tf.keras.datasets.cifar10 automatically reads from keras cache; ensure downloaded.

        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        self.x_train_raw = x_train.astype("float32") / 255.0
        self.x_test_raw = x_test.astype("float32") / 255.0
        if self.standardize:
            self.x_train = self._standardize(self.x_train_raw)
            self.x_test = self._standardize(self.x_test_raw)
        elif self.normalize:
            self.x_train = self.x_train_raw
            self.x_test = self.x_test_raw
        else:
            self.x_train = x_train.astype("float32")
            self.x_test = x_test.astype("float32")
        self.y_train = y_train.squeeze().astype("int64")
        self.y_test = y_test.squeeze().astype("int64")

    def _standardize(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean.reshape(1, 1, 1, 3)) / self.std.reshape(1, 1, 1, 3)

    def inverse_standardize(self, data: np.ndarray) -> np.ndarray:
        return data * self.std.reshape(1, 1, 1, 3) + self.mean.reshape(1, 1, 1, 3)

    def get_seed_batch(
        self,
        batch_size: int,
        strategy: str = "random",
        indices: Optional[Sequence[int]] = None,
        allow_replacement: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = rng or np.random.default_rng(self.settings.random_state)
        if indices is not None:
            indices = np.asarray(indices)
        elif strategy == "random":
            indices = rng.choice(len(self.x_test), size=batch_size, replace=allow_replacement)
        elif strategy == "sequential":
            start = rng.integers(0, max(1, len(self.x_test) - batch_size))
            indices = np.arange(start, start + batch_size)
        else:
            raise ValueError(f"Unknown seed selection strategy: {strategy}")

        seed_images = self.x_test[indices]
        seed_labels = self.y_test[indices]
        return seed_images, seed_labels, indices

    def to_tensor(self, data: np.ndarray) -> tf.Tensor:
        return tf.convert_to_tensor(data, dtype=tf.float32)

    def clip_to_valid_range(self, data: tf.Tensor) -> tf.Tensor:
        if self.standardize:
            # When standardized, data is already unbounded; fall back to clipping in raw space.
            denorm = self.inverse_standardize(data.numpy())
            denorm = np.clip(denorm, 0.0, 1.0)
            return tf.convert_to_tensor(self._standardize(denorm), dtype=tf.float32)
        return tf.clip_by_value(data, 0.0, 1.0)

    def denormalize_for_saving(self, data: np.ndarray) -> np.ndarray:
        if self.standardize:
            data = self.inverse_standardize(data)
        return np.clip(data * 255.0, 0, 255).astype("uint8")
