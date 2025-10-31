from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class SuspiciousCase:
    seed_index: int
    iteration: int
    original_label: int
    predictions_before: Dict[str, int]
    predictions_after: Dict[str, int]
    confidences_before: Dict[str, float]
    confidences_after: Dict[str, float]
    coverage_after: Dict[str, float]
    l2_distance: float
    linf_distance: float
    image_path: Optional[str] = None
    delta_path: Optional[str] = None
    heatmap_path: Optional[str] = None


@dataclass
class SuspiciousReport:
    output_path: Path
    cases: List[SuspiciousCase] = field(default_factory=list)

    def add_case(self, case: SuspiciousCase) -> None:
        self.cases.append(case)

    def to_serializable(self) -> List[Dict[str, object]]:
        return [asdict(case) for case in self.cases]

    def save_json(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_serializable(), f, indent=2)

    def save_csv(self, path: Optional[Path] = None) -> None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("pandas is required to export CSV reports") from exc

        target = path or self.output_path.with_suffix(".csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(self.to_serializable())
        frame.to_csv(target, index=False)
