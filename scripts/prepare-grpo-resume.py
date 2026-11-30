"""Prepare a stopped GRPO run to resume from its latest complete checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments import read_json, write_json


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(config, step, attempt_name, log):
    results = ROOT / config["results_dir"]
    checkpoints = ROOT / config["output_dir"]
    checkpoint = checkpoints / f"checkpoint-{step}"
    if (read_json(results / "provenance.json")["config"] != config
            or read_json(checkpoints / "training-manifest.json")["config"] != config):
        raise RuntimeError("The saved run uses a different training configuration")
    complete_steps = [int(path.name.removeprefix("checkpoint-")) for path in checkpoints.glob("checkpoint-*")
                      if (path / "trainer_state.json").is_file()]
    if not complete_steps or max(complete_steps) != step:
        raise RuntimeError("The requested step is not the checkpoint the trainer will resume")
    if (read_json(checkpoint / "trainer_state.json")["global_step"] != step
            or read_json(checkpoint / "step.json")["step"] != step):
        raise RuntimeError("Checkpoint step metadata is inconsistent")
    weights = "adapter_model.safetensors"
    for name in (weights, "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        if not (checkpoint / name).stat().st_size:
            raise RuntimeError(f"Empty checkpoint file: {name}")

    metrics_path = results / "metrics.jsonl"
    progress_path = results / "progress.json"
    times_path = results / "step-times.json"
    progress = read_json(progress_path)
    history = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    history = [row for row in history if row["step"] <= step]
    times = [row for row in read_json(times_path) if row["step"] <= step]
    expected = list(range(1, step + 1))
    if ([row["step"] for row in history if "reward" in row] != expected
            or [row["step"] for row in times] != expected):
        raise RuntimeError("Metrics through the resume checkpoint are missing or duplicated")

    # Transformers 5.19 loads only adapter subdirectories when it finds ref/.
    # Keep the original root files for PEFT merging and expose the same weights
    # in the named layout expected by Trainer when restoring several adapters.
    aliases = ("adapter_config.json", weights)
    if (checkpoint / "ref" / weights).is_file():
        policy = checkpoint / "default"
        if not policy.exists():
            staged = checkpoint / "default.resume-tmp"
            staged.mkdir()
            for name in aliases:
                shutil.copy2(checkpoint / name, staged / name)
            staged.replace(policy)
        if any(file_hash(checkpoint / name) != file_hash(policy / name) for name in aliases):
            raise RuntimeError("Named policy files differ from the original checkpoint")

    archive = results / attempt_name
    archive.mkdir(exist_ok=False)
    for path in (metrics_path, progress_path, times_path, results / "provenance.json"):
        shutil.copy2(path, archive / path.name)
    if log is not None:
        shutil.copy2(log, archive / "stdout.log")
    info = {"resume_from_step": step, "last_logged_step": progress["step"],
            "checkpoint_policy_sha256": file_hash(checkpoint / weights),
            "named_policy_alias": (checkpoint / "default" / weights).is_file(),
            "retained_step_wall_time_s": sum(row["wall_time_s"] for row in times)}
    write_json(archive / "resume.json", info)
    temporary = metrics_path.with_suffix(".resume-tmp")
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8")
    temporary.replace(metrics_path)
    write_json(progress_path, {"step": step, "metrics": history})
    write_json(times_path, times)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--archive", required=True, help="New log archive directory name")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.archive in (".", "..") or Path(args.archive).name != args.archive:
        parser.error("--archive must be a single directory name")
    prepare(read_json(args.config), args.step, args.archive, args.log)
