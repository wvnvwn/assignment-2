from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf


@dataclass
class GradientConstraint:
    mode: str = "light"
    occlusion_shape: Tuple[int, int] = (8, 8)
    start_point: Optional[Tuple[int, int]] = None
    seed: int = 1337

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def apply(self, gradients: tf.Tensor) -> tf.Tensor:
        if self.mode not in {"light", "occlusion", "blackout", "none"}:
            raise ValueError(f"Unsupported transformation mode: {self.mode}")
        if self.mode == "none":
            return gradients

        grads_np = gradients.numpy() if isinstance(gradients, tf.Tensor) else gradients
        grads_np = np.array(grads_np, dtype=np.float32)

        if self.mode == "light":
            mean_val = float(np.mean(grads_np))
            constrained = np.full_like(grads_np, mean_val, dtype=np.float32)
        elif self.mode == "occlusion":
            constrained = np.zeros_like(grads_np, dtype=np.float32)
            start = self.start_point
            if start is None:
                max_row = grads_np.shape[1] - self.occlusion_shape[0]
                max_col = grads_np.shape[2] - self.occlusion_shape[1]
                start = (
                    self.rng.integers(0, max(1, max_row + 1)),
                    self.rng.integers(0, max(1, max_col + 1)),
                )
            r, c = start
            r2 = min(r + self.occlusion_shape[0], grads_np.shape[1])
            c2 = min(c + self.occlusion_shape[1], grads_np.shape[2])
            constrained[:, r:r2, c:c2, :] = grads_np[:, r:r2, c:c2, :]
        elif self.mode == "blackout":
            constrained = np.zeros_like(grads_np, dtype=np.float32)
            max_row = grads_np.shape[1] - self.occlusion_shape[0]
            max_col = grads_np.shape[2] - self.occlusion_shape[1]
            r = self.rng.integers(0, max(1, max_row + 1))
            c = self.rng.integers(0, max(1, max_col + 1))
            r2 = min(r + self.occlusion_shape[0], grads_np.shape[1])
            c2 = min(c + self.occlusion_shape[1], grads_np.shape[2])
            patch = grads_np[:, r:r2, c:c2, :]
            sign = -1.0 if np.mean(patch) < 0 else 1.0
            constrained[:, r:r2, c:c2, :] = sign
        else:
            constrained = grads_np

        return tf.convert_to_tensor(constrained, dtype=gradients.dtype if isinstance(gradients, tf.Tensor) else tf.float32)
