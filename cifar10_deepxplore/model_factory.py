from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import tensorflow as tf

from .config import DeepXploreSettings, ModelConfig


class ResNetFactory:
    """Factory for creating ResNet50 models tailored to CIFAR-10."""

    def __init__(self, settings: DeepXploreSettings) -> None:
        self.settings = settings

    def build(
        self,
        weights_path: Optional[Path] = None,
        saved_model_dir: Optional[Path] = None,
        compile_model: bool = False,
    ) -> tf.keras.Model:
        """
        Loading policy (robust & unified):
          1) If saved_model_dir is given        → load SavedModel directory
          2) If weights_path is a directory     → treat as SavedModel and load
          3) If weights_path is a file (.h5/.keras):
             3.a) Try load_model(file) as a FULL Keras model
             3.b) If 3.a fails, build CIFAR10 arch and call load_weights(file)
        NOTE: DO NOT use clone_model() to avoid graph mismatch.
        """
        # 1) Explicit SavedModel dir
        if saved_model_dir is not None:
            model = tf.keras.models.load_model(str(saved_model_dir), compile=False)
            if compile_model:
                model.compile(
                    optimizer=tf.keras.optimizers.SGD(),
                    loss="categorical_crossentropy",
                    metrics=["accuracy"],
                )
            return model

        model: Optional[tf.keras.Model] = None

        # 2) If "weights_path" actually points to a directory → SavedModel
        if weights_path is not None and Path(weights_path).is_dir():
            model = tf.keras.models.load_model(str(weights_path), compile=False)

        # 3) If file → try FULL Keras model first
        if model is None and weights_path is not None and Path(weights_path).is_file():
            try:
                model = tf.keras.models.load_model(str(weights_path), compile=False)
            except Exception:
                model = None

        # 4) Fallback: build the CIFAR-10 head and load weights
        if model is None:
            inputs = tf.keras.Input(shape=self.settings.input_shape)
            base = tf.keras.applications.ResNet50(
                include_top=False,
                weights=None,           # CIFAR-10 전용이므로 기본은 None
                input_tensor=inputs,
                pooling="avg",
            )
            logits = tf.keras.layers.Dense(self.settings.num_classes, name="logits")(base.output)
            predictions = tf.keras.layers.Activation("softmax", name="predictions")(logits)
            model = tf.keras.Model(inputs=inputs, outputs=predictions, name="resnet50_cifar10")

            if weights_path is not None and Path(weights_path).is_file():
                model.load_weights(str(weights_path))

        if compile_model:
            model.compile(
                optimizer=tf.keras.optimizers.SGD(),
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )
        return model


def load_resnet_models(
    model_configs: Sequence[ModelConfig],
    settings: DeepXploreSettings,
    compile_model: bool = False,
) -> List[tf.keras.Model]:
    factory = ResNetFactory(settings)
    models: List[tf.keras.Model] = []
    for config in model_configs:
        model = factory.build(
            weights_path=config.resolve_weight_path(),
            saved_model_dir=config.resolve_saved_model_dir(),
            compile_model=compile_model,
        )
        models.append(model)
    return models
