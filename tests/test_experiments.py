"""Failure isolation, resume validation, and matched batch summaries."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import experiments, sweep


def record(config):
    return {"config": config, "runtime": {"VLLM_BATCH_INVARIANT": "0"},
            "stats": {"config": config["label"], "n_prompts": 1, "batch_size": config["batch_size"],
                      "tokens_per_sec": 2.0, "generated_tokens": 4, "wall_time_s": 2.0,
                      "mean_output_len": 4.0, "accuracy": 1.0,
                      "mean_acceptance_length": None, "acceptance_rate": None},
            "examples": [{"question": "one", "answer": "42", "completion": "#### 42"}]}


def test_completed_archive_resumes_without_launching_child(tmp_path, monkeypatch):
    config = {"label": "baseline_bs4", "batch_size": 4, "n_prompts": 1}
    saved = record(config)
    experiments.write_json(tmp_path / "outputs.json", saved)
    monkeypatch.setattr(experiments.subprocess, "run", lambda *a, **k: pytest.fail("repeated a finished run"))
    assert experiments.run_eval(tmp_path, tmp_path, config) == saved


def test_archive_with_wrong_inputs_not_reused(tmp_path):
    config = {"label": "baseline_bs4", "batch_size": 4, "n_prompts": 1}
    saved = record(config)
    saved["config"] = dict(config, batch_size=8)
    experiments.write_json(tmp_path / "outputs.json", saved)
    with pytest.raises(RuntimeError, match="differs"):
        experiments.run_eval(tmp_path, tmp_path, config)


def test_failed_child_keeps_other_modes_archive(tmp_path, monkeypatch):
    first = tmp_path / "baseline" / "outputs.json"
    experiments.write_json(first, {"completed": True})
    monkeypatch.setattr(experiments.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=7))
    with pytest.raises(experiments.ExperimentRunError):
        experiments.run_eval(tmp_path, tmp_path / "specdec", {"label": "specdec"})
    assert json.loads(first.read_text()) == {"completed": True}


@pytest.mark.parametrize("message, expected", [
    ("INFO Free memory on device (10/12 GiB).\nValueError: unknown parameter", False),
    ("torch.OutOfMemoryError: CUDA out of memory", True),
    ("Free memory is less than desired GPU memory utilization", True),
])
def test_only_actual_memory_errors_are_skipped(tmp_path, message, expected):
    path = tmp_path / "stdout.log"
    path.write_text(message)
    assert experiments.ExperimentRunError("failure", path).is_memory_error is expected


def test_batch_summary_uses_matching_baseline_for_each_batch():
    config = {"n_prompts": 200, "batch_sizes": [1, 4], "draft_lengths": [2]}
    runs = {}
    for batch, base, spec in ((1, 80, 120), (4, 300, 330)):
        for name, speed in ((f"baseline_bs{batch}", base), (f"specdec_g2_bs{batch}", spec)):
            runs[name] = {"status": "complete", "stats": {
                "tokens_per_sec": speed, "mean_acceptance_length": 2.6,
                "acceptance_rate": 0.8, "accuracy": 0.8}}
    summary = sweep._make_summary(config, runs, "hash")
    assert [r["speedup"] for r in summary["rows"]] == [1.5, 1.1]


def test_archive_accuracy_is_independently_checked():
    config = {"label": "baseline_bs1", "batch_size": 1, "n_prompts": 1}
    saved = record(config)
    saved["examples"][0]["completion"] = "#### 7"
    with pytest.raises(RuntimeError, match="recomputed rewards"):
        experiments.validate_archive(saved, config)
