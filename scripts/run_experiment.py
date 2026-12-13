"""Uso: python scripts/run_experiment.py --config configs/<nome>.yaml

Para correr em background com log:
  python scripts/run_experiment.py --config configs/X.yaml > results/X.log 2>&1
Se o processo cair, voltar a correr o mesmo comando: retoma do JSONL.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from termo.runner import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    run(cfg, ROOT)
