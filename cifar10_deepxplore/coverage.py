from __future__ import annotations

import random
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import tensorflow as tf


class ActivationCoverage:
    """Tracks neuron coverage for a single model."""

    def __init__(self, model: tf.keras.Model, threshold: float = 0.4, name: str | None = None) -> None:
        self.model = model
        self.threshold = threshold
        self.name = name or model.name
        self.layer_names = self._discover_layers()
        self.coverage: Dict[Tuple[str, int], bool] = {}
        self._probe_models: Dict[str, tf.keras.Model] = {}
        self._multi_probe: tf.keras.Model | None = None
        self._build_tables()

    def _discover_layers(self) -> List[str]:
        layer_names: List[str] = []
        for layer in self.model.layers:
            if not hasattr(layer, "output_shape"):
                continue
            if layer.__class__.__name__.startswith("Input"):
                continue
            if "input" in layer.name:
                continue
            output_shape = layer.output_shape
            if output_shape is None:
                continue
            if isinstance(output_shape, list):
                continue
            if len(output_shape) <= 1:
                continue
            layer_names.append(layer.name)
        return layer_names

    def _build_tables(self) -> None:
        # initialize coverage table
        for layer_name in self.layer_names:
            layer = self.model.get_layer(layer_name)
            neuron_count = layer.output_shape[-1]
            for idx in range(neuron_count):
                self.coverage[(layer_name, idx)] = False

            # [important] use layer(self.model.input) instead of layer.output to reconstruct the current graph
            layer_out = layer(self.model.input)
            self._probe_models[layer_name] = tf.keras.Model(
                inputs=self.model.input,
                outputs=layer_out,
            )

        # try to build a multi-probe model if possible
        try:
            outputs = [self.model.get_layer(name)(self.model.input) for name in self.layer_names]
            self._multi_probe = tf.keras.Model(
                inputs=self.model.input,
                outputs=outputs,
            )
        except Exception:
            self._multi_probe = None

    @staticmethod
    def _scale_tensor(tensor: tf.Tensor, eps: float = 1e-8) -> tf.Tensor:
        min_val = tf.reduce_min(tensor)
        max_val = tf.reduce_max(tensor)
        return (tensor - min_val) / (max_val - min_val + eps)

    def update(self, inputs: tf.Tensor) -> None:
        outputs = None
        if self._multi_probe is not None:
            try:
                outputs = self._multi_probe(inputs, training=False)
            except Exception:
                outputs = None
        if outputs is None:
            outputs = []
            for layer_name in self.layer_names:
                probe = self._probe_models.get(layer_name)
                if probe is None:
                    # defensive reconstruction
                    out_tensor = self.model.get_layer(layer_name)(self.model.input)
                    probe = tf.keras.Model(inputs=self.model.input, outputs=out_tensor)
                    self._probe_models[layer_name] = probe
                # if an exception occurs here, reconstruct again
                try:
                    out = probe(inputs, training=False)
                except Exception:
                    out_tensor = self.model.get_layer(layer_name)(self.model.input)
                    probe = tf.keras.Model(inputs=self.model.input, outputs=out_tensor)
                    self._probe_models[layer_name] = probe
                    out = probe(inputs, training=False)
                outputs.append(out)

        # update coverage
        for layer_name, output in zip(self.layer_names, outputs):
            # assume batch=1
            scaled = self._scale_tensor(output[0])

            # rank-robust axis calculation: keep the last axis (channel) and average the rest
            rank = len(scaled.shape)
            if rank >= 2:
                axes = tuple(range(rank - 1))  # keep only the last axis (channel)
                means = tf.reduce_mean(scaled, axis=axes)
            elif rank == 1:
                # already a channel vector
                means = scaled
            else:  # rank == 0 → scalar case: consider it as a single channel
                means = tf.expand_dims(scaled, axis=0)

            # always 1D
            means_np = means.numpy().reshape(-1)

            # if the channel count doesn't match the layer definition, update the smaller one
            neuron_count = self.model.get_layer(layer_name).output_shape[-1]
            limit = int(min(len(means_np), neuron_count))

            for idx in range(limit):
                key = (layer_name, idx)
                if not self.coverage[key] and float(means_np[idx]) > self.threshold:
                    self.coverage[key] = True

    def coverage_ratio(self) -> float:
        if not self.coverage:
            return 0.0
        covered = sum(1 for value in self.coverage.values() if value)
        return covered / float(len(self.coverage))

    def uncovered_neurons(self) -> List[Tuple[str, int]]:
        return [key for key, covered in self.coverage.items() if not covered]

    def sample_target(self) -> Tuple[str, int]:
        candidates = self.uncovered_neurons()
        if not candidates:
            candidates = list(self.coverage.keys())
        return random.choice(candidates)

    def activation_mean(self, layer_name: str, neuron_idx: int, inputs: tf.Tensor) -> tf.Tensor:
        probe = self._probe_models[layer_name]
        activation = probe(inputs, training=False)
        scaled = self._scale_tensor(activation)
        axes = tuple(range(len(scaled.shape) - 1))
        means = tf.reduce_mean(scaled, axis=axes)
        return means[..., neuron_idx]

    def summary(self) -> Dict[str, float]:
        return {
            "model": self.name,
            "covered_neurons": float(sum(self.coverage.values())),
            "total_neurons": float(len(self.coverage)),
            "coverage_ratio": self.coverage_ratio(),
        }
