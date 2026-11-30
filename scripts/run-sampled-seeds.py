"""Repeat the warmed serial 3B comparison and aggregate matched seed pairs."""

from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiments import read_json, write_json
from src.sweep import run_sweep


def main():
    seed_zero = read_json(ROOT / "benchmarks/rtx5070-batch-sweep/summary.json")
    profile = read_json(ROOT / "config/sweep.json")
    control = next(row for row in seed_zero["rows"]
                   if row["batch_size"] == 1 and row["draft_length"] == 2)
    source_zero = "benchmarks/rtx5070-batch-sweep/summary.json"
    rows = [dict(control, seed=0, source=source_zero)]
    for seed in (1, 2):
        path = f"results/grpo-drift-seeds/seed-{seed}"
        config = dict(profile, seed=seed, batch_sizes=[1], draft_lengths=[2], output_dir=path)
        status = run_sweep(config, ROOT)
        if status:
            return status
        source = f"{path}/summary.json"
        summary = read_json(ROOT / source)
        if len(summary["rows"]) != 1:
            raise RuntimeError(f"Missing matched baseline and speculative pair at seed {seed}")
        rows.append(dict(summary["rows"][0], seed=seed, source=source,
                         question_hash=summary["questions_sha256"]))
        keys = ("baseline_tokens_per_sec", "specdec_tokens_per_sec", "speedup",
                "mean_acceptance_length", "acceptance_rate", "baseline_accuracy", "specdec_accuracy")
        aggregate = {key: {"mean": statistics.mean(row[key] for row in rows),
                           "sample_std": statistics.stdev(row[key] for row in rows)} for key in keys}
        write_json(ROOT / "benchmarks/rtx5070-grpo-drift/sampled-seeds.json", {
            "complete": len(rows) == 3, "rows": rows, "aggregate": aggregate,
            "note": "Seed controls both held-out question selection and token sampling.",
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
