from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

from .config import DeepXploreSettings, ModelConfig, set_global_seed
from .coverage import ActivationCoverage
from .data_module import Cifar10DataModule
from .model_factory import load_resnet_models
from .reporting import SuspiciousCase, SuspiciousReport
from .transform import GradientConstraint


def _normalize_gradients(grads: tf.Tensor, eps: float = 1e-8) -> tf.Tensor:
    norm = tf.norm(grads)
    return grads / (norm + eps)


class DeepXploreRunner:
    def __init__(
        self,
        model_configs: Sequence[ModelConfig],
        settings: DeepXploreSettings,
        data_module: Optional[Cifar10DataModule] = None,
        constraint: Optional[GradientConstraint] = None,
        compile_models: bool = False,
    ) -> None:
        set_global_seed(settings.random_state)
        self.settings = settings
        self.data_module = data_module or Cifar10DataModule(settings)
        self.models = load_resnet_models(model_configs, settings, compile_model=compile_models)
        self.model_names = [config.name for config in model_configs]
        self.coverages = [
            ActivationCoverage(model, threshold=settings.coverage_threshold, name=name)
            for model, name in zip(self.models, self.model_names)
        ]
        self.constraint = constraint or GradientConstraint(
            mode=settings.transformation,
            occlusion_shape=settings.occlusion_shape,
            seed=settings.random_state,
        )
        self.report = SuspiciousReport(settings.report_path)
        self.output_dir = settings.ensure_output_dir()

    def run(
        self,
        num_seeds: Optional[int] = None,
        indices: Optional[Sequence[int]] = None,
        seed_selection_strategy: str = "random",
    ) -> SuspiciousReport:
        batch_size = num_seeds or self.settings.seed_batch_size
        seed_images, seed_labels, seed_indices = self.data_module.get_seed_batch(
            batch_size,
            strategy=seed_selection_strategy,
            indices=indices,
            allow_replacement=False,
        )

        for image, label, seed_index in zip(seed_images, seed_labels, seed_indices):
            self._process_seed(image, int(label), int(seed_index))

        self.report.save_json()
        return self.report

    def _process_seed(self, image: np.ndarray, true_label: int, seed_index: int) -> None:
        batch = image[np.newaxis, ...]
        tensor = tf.convert_to_tensor(batch, dtype=tf.float32)

        predictions_before, confidences_before = self._predict_all(tensor)
        for coverage in self.coverages:
            coverage.update(tensor)


        if self._is_differential(predictions_before):
            mutated = batch
            predictions_after = predictions_before
            confidences_after = confidences_before
            iteration = 0
        else:
            mutated, logits_after, iteration = self._optimize(tensor, predictions_before)
            if mutated is None or logits_after is None:
                return
            predictions_after, confidences_after = self._parse_predictions(logits_after)

        if not self._is_differential(predictions_after):
            return

        mutated_np = np.squeeze(mutated, axis=0)
        original_np = np.squeeze(batch, axis=0)
        l2_distance = float(np.linalg.norm(mutated_np - original_np))
        linf_distance = float(np.max(np.abs(mutated_np - original_np)))

        image_path, delta_path = self._save_artifacts(
            mutated_np,
            original_np,
            seed_index,
            predictions_after,
            iteration,
        )

        coverage_summary = {
            tracker.name: tracker.coverage_ratio() for tracker in self.coverages
        }

        case = SuspiciousCase(
            seed_index=seed_index,
            iteration=iteration,
            original_label=true_label,
            predictions_before=predictions_before,
            predictions_after=predictions_after,
            confidences_before=confidences_before,
            confidences_after=confidences_after,
            coverage_after=coverage_summary,
            l2_distance=l2_distance,
            linf_distance=linf_distance,
            image_path=str(image_path) if image_path else None,
            delta_path=str(delta_path) if delta_path else None,
        )
        self.report.add_case(case)

    def _predict_all(self, tensor: tf.Tensor) -> Tuple[Dict[str, int], Dict[str, float]]:
        predictions: Dict[str, int] = {}
        confidences: Dict[str, float] = {}
        for model, name in zip(self.models, self.model_names):
            logits = model(tensor, training=False).numpy()
            label = int(np.argmax(logits[0]))
            predictions[name] = label
            confidences[name] = float(logits[0, label])
        return predictions, confidences

    def _parse_predictions(
        self, logits_list: List[np.ndarray]
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
        predictions: Dict[str, int] = {}
        confidences: Dict[str, float] = {}
        for logits, name in zip(logits_list, self.model_names):
            label = int(np.argmax(logits[0]))
            predictions[name] = label
            confidences[name] = float(logits[0, label])
        return predictions, confidences

    def _is_differential(self, predictions: Dict[str, int]) -> bool:
        return len(set(predictions.values())) > 1

    def _optimize(
        self,
        tensor: tf.Tensor,
        predictions_before: Dict[str, int],
    ) -> Tuple[Optional[np.ndarray], Optional[List[np.ndarray]], int]:
        target_label = predictions_before[self.model_names[self.settings.target_model_index]]
        image_var = tf.Variable(tensor)

        logits_after: Optional[List[np.ndarray]] = None
        iteration_reached = 0

        for iteration in range(1, self.settings.max_iterations + 1):
            targets = [coverage.sample_target() for coverage in self.coverages]
            with tf.GradientTape() as tape:
                logits = [model(image_var, training=False) for model in self.models]
                diff_loss = tf.constant(0.0, dtype=tf.float32)
                for index, logit in enumerate(logits):
                    prob = tf.gather(logit[0], target_label)
                    diff_component = tf.math.log(prob + 1e-8)
                    if index == self.settings.target_model_index:
                        diff_loss -= self.settings.diff_weight * diff_component
                    else:
                        diff_loss += self.settings.diff_weight * diff_component

                coverage_loss = tf.constant(0.0, dtype=tf.float32)
                for coverage, (layer_name, neuron_idx) in zip(self.coverages, targets):
                    coverage_loss += coverage.activation_mean(layer_name, neuron_idx, image_var)

                total_loss = diff_loss + self.settings.coverage_weight * coverage_loss

            grads = tape.gradient(total_loss, image_var)
            if grads is None:
                break
            grads = _normalize_gradients(grads)
            grads = self.constraint.apply(grads)
            image_var.assign_add(self.settings.step_size * grads)
            image_var.assign(tf.clip_by_value(image_var, 0.0, 1.0))

            logits_after = [model(image_var, training=False).numpy() for model in self.models]
            predicted_labels = [int(np.argmax(logit[0])) for logit in logits_after]

            for coverage in self.coverages:
                coverage.update(image_var)

            iteration_reached = iteration

            if len(set(predicted_labels)) > 1:
                return image_var.numpy(), logits_after, iteration

        return None, None, iteration_reached

    def _save_artifacts(
        self,
        mutated: np.ndarray,
        original: np.ndarray,
        seed_index: int,
        predictions_after: Dict[str, int],
        iteration: int,
    ) -> Tuple[Optional[Path], Optional[Path]]:
        output_dir = self.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        label_signature = "_".join(
            f"{name}-{label}" for name, label in predictions_after.items()
        )
        base_name = f"seed{seed_index:05d}_iter{iteration:03d}_{label_signature}"
        image_path = output_dir / f"{base_name}.png"
        delta_path = output_dir / f"{base_name}_delta.png"

        mutated_uint8 = self.data_module.denormalize_for_saving(mutated[np.newaxis, ...])[0]
        original_uint8 = self.data_module.denormalize_for_saving(original[np.newaxis, ...])[0]

        Image.fromarray(mutated_uint8).save(image_path)

        if self.settings.save_deltas:
            delta = mutated - original
            delta_scaled = (delta - delta.min()) / (delta.max() - delta.min() + 1e-8)
            delta_uint8 = (delta_scaled * 255.0).clip(0, 255).astype("uint8")
            Image.fromarray(delta_uint8).save(delta_path)
        else:
            delta_path = None

        return image_path, delta_path
