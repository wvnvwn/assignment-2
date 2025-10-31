import json
import os
import subprocess
import sys
from pathlib import Path
import shutil

# === detect the project root ===
# assume the folder where test_code.py is located is the project root
ROOT = Path(__file__).resolve().parent

PY = sys.executable
TRAINER = (ROOT / "trainer.py").resolve()
RUN_DXP = (ROOT / "run_deepxplore.py").resolve()
MODELS_DIR = ROOT / "trained_models"
SMOKE_DIR = ROOT / "_smoke_results"
REPORT = SMOKE_DIR / "report.json"

def run(cmd):
    print(">>", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), cwd=str(ROOT), check=True)

def assert_exists(p: Path, what: str):
    if not p.exists():
        raise FileNotFoundError(f"{what} not found: {p}")

def main():
    # 0) check the existence of the required scripts
    assert_exists(TRAINER, "trainer.py")
    assert_exists(RUN_DXP, "run_deepxplore.py")

    # 1) (optional) if the model is not exist, train the light model only
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    m_light = MODELS_DIR / "resnet50_light.h5"
    if not m_light.exists():
        run([PY, TRAINER, "--preset", "resnet50_light", "--epochs", "2"])

    # 2) Run DeepXplore with a small number of seeds
    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    m_heavy = MODELS_DIR / "resnet50_heavy.h5"
    m_scratch = MODELS_DIR / "resnet50_scratch.h5"

    weights_args = [
        "--weights", f"model_A:{m_light.as_posix()}",
        "--weights", f"model_B:{(m_heavy if m_heavy.exists() else m_light).as_posix()}",
    ]
    if m_scratch.exists():
        weights_args += ["--weights", f"model_C:{m_scratch.as_posix()}"]

    cmd = [
        PY, RUN_DXP,
        *weights_args,
        "--num_seeds", "5",
        "--output_dir", SMOKE_DIR.as_posix(),
        "--report", REPORT.as_posix(),
        "--strategy", "sequential",
    ]
    run(cmd)

    # 3) validate the outputs
    if not REPORT.exists():
        raise RuntimeError("report.json not produced")
    data_text = REPORT.read_text(encoding="utf-8")
    data = json.loads(data_text)

    # handle both list and dict in report.json
    if isinstance(data, list):
        cases = data
    elif isinstance(data, dict):
        cases = data.get("cases", [])
    else:
        raise TypeError(f"Unexpected report.json type: {type(data)}")

    print(f"[OK] cases: {len(cases)}")

if __name__ == "__main__":
    main()
