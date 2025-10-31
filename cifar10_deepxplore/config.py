from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    """Configuration describing how to instantiate a CIFAR-10 model."""

    name: str
    weight_path: Optional[Path] = None
    saved_model_dir: Optional[Path] = None

    def resolve_weight_path(self) -> Optional[Path]:
        return None if self.weight_path is None else Path(self.weight_path)

    def resolve_saved_model_dir(self) -> Optional[Path]:
        return None if self.saved_model_dir is None else Path(self.saved_model_dir)


@dataclass
class DeepXploreSettings:
    """Hyper-parameters steering the DeepXplore search."""

    input_shape: Tuple[int, int, int] = (32, 32, 3)
    num_classes: int = 10
    diff_weight: float = 0.5
    coverage_weight: float = 0.01
    step_size: float = 0.01
    max_iterations: int = 50
    coverage_threshold: float = 0.4
    target_model_index: int = 0
    transformation: str = "light"
    occlusion_shape: Tuple[int, int] = (8, 8)
    seed_batch_size: int = 32
    suspicious_output_dir: Path = field(default_factory=lambda: Path("suspicious_samples"))
    report_path: Path = field(default_factory=lambda: Path("deepxplore_report.json"))
    random_state: int = 1337
    save_deltas: bool = True
    save_heatmaps: bool = False
    heatmap_cmap: str = "inferno"

    def ensure_output_dir(self) -> Path:
        self.suspicious_output_dir.mkdir(parents=True, exist_ok=True)
        return self.suspicious_output_dir


def set_global_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        pass
