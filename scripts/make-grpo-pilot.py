"""Materialize a separate thirty-step pilot from the full drift recipe."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments import read_json, write_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", choices=("5e-5", "1e-4"))
    args = parser.parse_args()
    full = read_json(ROOT / "config/train_grpo_drift.json")
    name = f"grpo-drift-pilot-{args.rate}"
    pilot = dict(full, learning_rate=float(args.rate), max_steps=30, save_steps=30,
                 output_dir=f"checkpoints/{name}", results_dir=f"results/{name}")
    path = ROOT / ".cache/gpu-validation" / f"{name}.json"
    write_json(path, pilot)
    print(path.relative_to(ROOT))
