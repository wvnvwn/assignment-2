from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

from cifar10_deepxplore import (
    Cifar10DataModule,
    DeepXploreRunner,
    DeepXploreSettings,
    ModelConfig,
)


def _parse_model_specs(weights: Sequence[str], saved_models: Sequence[str]) -> List[ModelConfig]:
    """
    Parse 'name:path' specifications into ModelConfig objects.

    Notes:
      - We keep backward compatibility: both --weights and --saved_model are accepted.
      - The actual loading semantics (model-vs-weights-vs-SavedModel) are handled
        in model_factory.py (next step), where we will try:
          1) SavedModel dir
          2) Keras model file (.h5/.keras)
          3) Fallback to building the arch and calling load_weights()
    """
    configs: List[ModelConfig] = []
    for spec in weights:
        if ":" not in spec:
            raise ValueError("Weight specs must follow 'name:path'")
        name, path = spec.split(":", 1)
        # We intentionally store this in weight_path; model_factory will interpret
        # directories as SavedModel, files as Keras model or weights file.
        configs.append(ModelConfig(name=name, weight_path=Path(path)))
    for spec in saved_models:
        if ":" not in spec:
            raise ValueError("Saved model specs must follow 'name:path_to_saved_model_dir'")
        name, path = spec.split(":", 1)
        configs.append(ModelConfig(name=name, saved_model_dir=Path(path)))
    if len(configs) < 2:
        raise ValueError("At least two models must be provided for differential testing")
    return configs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run DeepXplore on CIFAR-10 ResNet50 models")
    parser.add_argument(
        "--weights",
        action="append",
        default=[],
        help=(
            "Model specification as 'name:path'. Accepts:\n"
            "  • Keras MODEL file (.h5/.keras)  → loaded as full model\n"
            "  • Keras WEIGHTS file (.h5)       → fallback to load_weights on matching arch\n"
            "  • SavedModel directory            → treated as SavedModel\n"
            "Provide multiple times for multiple models."
        ),
    )
    parser.add_argument(
        "--saved_model",
        action="append",
        default=[],
        help="Model specification as 'name:path_to_saved_model_dir' (SavedModel format).",
    )
    parser.add_argument(
        "--num_seeds",
        type=int,
        default=None,
        help="Number of seed samples to evaluate (default: settings.seed_batch_size).",
    )
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated CIFAR-10 test indices to use instead of random sampling.",
    )
    parser.add_argument("--diff_weight", type=float, default=0.5)
    parser.add_argument("--coverage_weight", type=float, default=0.01)
    parser.add_argument("--step_size", type=float, default=0.01)
    parser.add_argument("--max_iterations", type=int, default=50)
    parser.add_argument("--coverage_threshold", type=float, default=0.4)
    parser.add_argument("--target_model_index", type=int, default=0)
    parser.add_argument(
        "--transformation",
        choices=["light", "occlusion", "blackout", "none"],
        default="light",
    )
    parser.add_argument(
        "--occlusion_shape",
        default="8x8",
        help="Occlusion window size as 'HxW' (only for occlusion/blackout).",
    )
    parser.add_argument("--seed", type=int, default=1337, help="Random seed.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("suspicious_samples"),
        help="Directory to store generated samples.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("deepxplore_report.json"),
        help="Path to store the JSON report.",
    )
    parser.add_argument(
        "--strategy",
        choices=["random", "sequential"],
        default="random",
        help="Seed selection strategy.",
    )
    parser.add_argument("--standardize", action="store_true", help="Use z-score standardization instead of [0,1] scaling.")
    parser.add_argument("--save_deltas", action="store_true", help="Save delta images alongside mutated samples.")
    parser.add_argument(
        "--no_save_deltas",
        action="store_true",
        help="Disable saving delta visualisations (overrides --save_deltas).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    model_configs = _parse_model_specs(args.weights, args.saved_model)

    height, width = 32, 32
    if args.occlusion_shape:
        try:
            h_str, w_str = args.occlusion_shape.lower().split("x")
            height, width = int(h_str), int(w_str)
        except ValueError as exc:
            # Fix message to match the actual flag name (--occlusion_shape)
            raise ValueError("--occlusion_shape must follow 'HxW'") from exc

    save_deltas = True
    if args.no_save_deltas:
        save_deltas = False
    elif args.save_deltas:
        save_deltas = True

    settings = DeepXploreSettings(
        diff_weight=args.diff_weight,
        coverage_weight=args.coverage_weight,
        step_size=args.step_size,
        max_iterations=args.max_iterations,
        coverage_threshold=args.coverage_threshold,
        target_model_index=args.target_model_index,
        transformation=args.transformation,
        occlusion_shape=(height, width),
        random_state=args.seed,
        suspicious_output_dir=args.output_dir,
        report_path=args.report,
        save_deltas=save_deltas,
    )

    data_module = Cifar10DataModule(settings, standardize=args.standardize)

    runner = DeepXploreRunner(
        model_configs=model_configs,
        settings=settings,
        data_module=data_module,
    )

    indices = None
    if args.indices:
        indices = [int(idx.strip()) for idx in args.indices.split(",") if idx.strip()]

    report = runner.run(num_seeds=args.num_seeds, indices=indices, seed_selection_strategy=args.strategy)
    print(f"Generated {len(report.cases)} suspicious samples. Report saved to {report.output_path}")


if __name__ == "__main__":
    main()
