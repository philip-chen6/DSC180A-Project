"""Durable experiment archives and sequential GPU subprocesses."""

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from src.reward import reward


class ExperimentRunError(RuntimeError):
    def __init__(self, message, log_path):
        super().__init__(message)
        self.log_path = Path(log_path)

    @property
    def is_memory_error(self):
        text = self.log_path.read_text(errors="replace").lower()
        return any(marker in text for marker in (
            "cuda out of memory", "torch.outofmemoryerror", "no available memory for the cache blocks",
            "not enough memory to hold even one", "is less than desired gpu memory utilization"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def record_provenance(root, directory, config, source_paths):
    """Resume only when scientific source files and settings still match."""
    root, directory = Path(root), Path(directory)
    hashes = {name: hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for name in source_paths}
    path = directory / "provenance.json"
    if path.exists():
        old = read_json(path)
        if old["config"] != config or old["source_sha256"] != hashes:
            raise RuntimeError(f"Experiment source/settings changed; choose a new output_dir: {directory}")
        return old
    packages = {}
    for package in ("torch", "vllm", "transformers", "datasets", "trl", "peft"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    result = {"config": config, "source_sha256": hashes, "packages": packages,
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()}
    write_json(path, result)
    return result


def validate_archive(record, config):
    if record["config"] != config:
        raise RuntimeError("Saved output config differs from the requested experiment")
    examples, stats = record["examples"], record["stats"]
    if len(examples) != config["n_prompts"] or stats["n_prompts"] != len(examples):
        raise RuntimeError("Incomplete output archive")
    if record["runtime"]["VLLM_BATCH_INVARIANT"] != "0":
        raise RuntimeError("Performance experiment unexpectedly used batch invariance")
    if stats["config"] != config.get("label", stats["config"]):
        raise RuntimeError("Output archive has the wrong experiment label")
    accuracy = sum(reward(e["completion"], e["answer"]) for e in examples) / len(examples)
    if stats["accuracy"] != accuracy:
        raise RuntimeError("Saved accuracy disagrees with recomputed rewards")
    for key in ("tokens_per_sec", "wall_time_s", "mean_output_len"):
        if not math.isfinite(stats[key]) or stats[key] <= 0:
            raise RuntimeError(f"Invalid measured {key}")
    if not math.isclose(stats["tokens_per_sec"], stats["generated_tokens"] / stats["wall_time_s"]):
        raise RuntimeError("Throughput disagrees with actual token and wall-time totals")
    if stats["batch_size"] != config.get("batch_size", 1):
        raise RuntimeError("Saved batch size differs from requested batch size")
    if "draft_model" in config:
        if (stats["acceptance_rate"] is None or stats["mean_acceptance_length"] is None
                or not 0 <= stats["acceptance_rate"] <= 1
                or not 1 <= stats["mean_acceptance_length"] <= config["num_speculative_tokens"] + 1):
            raise RuntimeError("Missing or invalid speculative acceptance counters")
    return record


def run_eval(root, directory, config):
    """Save each completed mode directly; a later failure cannot remove it."""
    root, directory = Path(root), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive, settings, log = (directory / name for name in ("outputs.json", "config.json", "stdout.log"))
    if archive.exists():
        return validate_archive(read_json(archive), config)
    write_json(settings, config)
    environment = dict(os.environ, VLLM_BATCH_INVARIANT="0", VLLM_WORKER_MULTIPROC_METHOD="spawn")
    print(f"Experiment: {config.get('label', directory.name)}; log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run([sys.executable, str(root / "run.py"), "eval", "--config", str(settings),
                                    "--outputs", str(archive)], cwd=root, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise ExperimentRunError(f"Evaluation failed with exit {completed.returncode}; see {log}", log)
    result = validate_archive(read_json(archive), config)
    print(json.dumps(result["stats"]), flush=True)
    return result
