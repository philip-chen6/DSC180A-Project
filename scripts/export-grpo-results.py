"""Audit completed local experiments and export compact, real-data artifacts.

Run from the activated WSL environment after train_grpo and staleness finish.
Large completion/model archives remain local; their SHA256 values are exported.
"""

import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_gsm8k
from src.experiments import fingerprint, read_json, validate_archive, write_json
from src.staleness import comparison_row, file_hash


def check_sources(directory):
    provenance = read_json(directory / "provenance.json")
    for name, expected in provenance["source_sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Source changed since experiment: {name}")
    return provenance


def plot_policy_drift(metrics, destination):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(9, 4.5))
    steps = [entry["step"] for entry in metrics]
    values = [entry["kl"] for entry in metrics]
    axis.plot(steps, values, alpha=0.3, label="Per-step estimate")
    axis.plot(steps, [statistics.mean(values[max(0, i - 9):i + 1]) for i in range(len(values))],
              label="10-step moving mean")
    axis.set(xlabel="GRPO optimizer step", ylabel="TRL rollout KL estimate",
             title="Training policy drift relative to its frozen reference")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def audit_step_zero(config, evaluation):
    """Verify a retained initial merge has exactly the original base weights."""
    merged = ROOT / evaluation["merged_dir"] / "step-0"
    if not merged.exists():
        return {"status": "merge reclaimed; tensor comparison unavailable"}
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    import torch
    original = Path(snapshot_download(config["model"], revision=config["model_revision"], local_files_only=True))
    before = read_json(original / "model.safetensors.index.json")["weight_map"]
    after = read_json(merged / "model.safetensors.index.json")["weight_map"]
    assert before.keys() == after.keys()
    elements = 0
    for name in before:
        with safe_open(str(original / before[name]), framework="pt", device="cpu") as a:
            with safe_open(str(merged / after[name]), framework="pt", device="cpu") as b:
                weight = a.get_tensor(name)
                assert torch.equal(weight, b.get_tensor(name)), name
                elements += weight.numel()
    return {"status": "exact base match", "tensors": len(before), "stored_elements": elements}


def main():
    config = read_json(ROOT / "config/grpo.json")
    evaluation = read_json(ROOT / "config/staleness.json")
    training_dir = ROOT / config["results_dir"]
    evaluation_dir = ROOT / evaluation["output_dir"]
    training = read_json(training_dir / "summary.json")
    staleness = read_json(evaluation_dir / "summary.json")
    provenance = {"training": check_sources(training_dir), "evaluation": check_sources(evaluation_dir)}
    assert training["config"] == config and training["completed_steps"] == config["max_steps"]
    assert training["steps_with_nonzero_gradient"] > 0
    assert training["adapter_sha256"]["0"] != training["adapter_sha256"][str(config["max_steps"])]
    metrics = [json.loads(line) for line in (training_dir / "metrics.jsonl").read_text().splitlines()]
    reward_points = [entry for entry in metrics if "reward" in entry]
    assert [entry["step"] for entry in reward_points] == list(range(1, config["max_steps"] + 1))
    assert all(0 <= entry["reward"] <= 1 and entry["loss"] is not None
               and entry["grad_norm"] is not None for entry in reward_points)
    train = load_gsm8k("train", config["n_train_prompts"], config["seed"])
    test = load_gsm8k("test", evaluation["n_prompts"], evaluation["seed"])
    assert not {entry["question"] for entry in train} & {entry["question"] for entry in test}
    expected = [(entry["question"], entry["answer"]) for entry in test]
    assert staleness["questions_sha256"] == fingerprint(expected)
    adapter_hashes, reference_hashes, archive_hashes, runs, audited_rows = {}, {}, {}, {}, []
    for step in evaluation["steps"]:
        adapter = ROOT / config["output_dir"] / f"checkpoint-{step}"
        adapter_hashes[str(step)] = file_hash(adapter / "adapter_model.safetensors")
        reference_hashes[str(step)] = file_hash(adapter / "ref/adapter_model.safetensors")
        assert reference_hashes[str(step)] == adapter_hashes["0"]
        if step:
            assert read_json(adapter / "trainer_state.json")["global_step"] == step
            assert (adapter / "optimizer.pt").exists()
        records = {}
        for mode in ("baseline", "specdec"):
            directory = evaluation_dir / f"step-{step}" / mode
            record = validate_archive(read_json(directory / "outputs.json"), read_json(directory / "config.json"))
            assert [(entry["question"], entry["answer"]) for entry in record["examples"]] == expected
            settings = record["config"]
            assert settings["temperature"] == settings["top_p"] == 1
            assert settings["max_tokens"] == 512 and settings["batch_size"] == 1
            assert settings["warmup_requests"] == 1 and settings["warmup_tokens"] == 64
            if mode == "specdec":
                assert settings["num_speculative_tokens"] == 2 and settings["draft_sample_method"] == "probabilistic"
                assert Path(settings["draft_model"]).name == evaluation["draft_revision"]
            log = (directory / "stdout.log").read_text()
            assert "CompilationMode.VLLM_COMPILE" in log and "CUDAGraphMode.FULL_AND_PIECEWISE" in log
            assert "dtype=torch.bfloat16" in log and "quantization=None" in log
            assert "Successfully reset prefix cache" in log
            merged = Path(settings["target_model"])
            # Merges may be deliberately reclaimed after evaluation on low disk.
            if merged.exists():
                merge = read_json(merged / "merge-manifest.json")
                assert merge["base_revision"] == config["model_revision"]
                assert merge["adapter_sha256"] == adapter_hashes[str(step)]
            label = record["stats"]["config"]
            runs[label] = record["stats"]
            archive_hashes[str((directory / "outputs.json").relative_to(ROOT))] = file_hash(directory / "outputs.json")
            records[mode] = record
        audited_rows.append(comparison_row(step, records["baseline"], records["specdec"]))
    assert audited_rows == staleness["rows"]
    from huggingface_hub import snapshot_download
    draft = Path(snapshot_download(evaluation["draft_model"], revision=evaluation["draft_revision"], local_files_only=True))
    assert {path.name: file_hash(path) for path in draft.glob("*.safetensors")} == staleness["draft_weight_sha256"]
    blocks = [{"start_step": start, "end_step": start + 24,
               "mean_reward": statistics.mean(entry["reward"] for entry in reward_points[start - 1:start + 24])}
              for start in (1, 26, 51, 76)]
    diagnostics = {
        "mean_rollout_reward": statistics.mean(entry["reward"] for entry in reward_points),
        "mean_rollout_kl": statistics.mean(entry["kl"] for entry in reward_points),
        "last_10_step_mean_rollout_kl": statistics.mean(entry["kl"] for entry in reward_points[-10:]),
        "zero_reward_variance_group_fraction": statistics.mean(entry["frac_reward_zero_std"] for entry in reward_points),
        "completion_clipped_fraction": statistics.mean(entry["completions/clipped_ratio"] for entry in reward_points),
    }
    exported = {"training": training, "training_diagnostics": diagnostics, "evaluation": staleness, "runs": runs,
                "reward_by_step": reward_points, "reward_blocks": blocks,
                "adapter_sha256": adapter_hashes, "frozen_reference_adapter_sha256": reference_hashes,
                "source_archive_sha256": archive_hashes,
                "provenance": provenance, "training_test_question_overlap": 0,
                "step_zero_weight_audit": audit_step_zero(config, evaluation),
                "limitations": [
                    "One training seed and 100 optimizer steps; four rollouts for one question per step.",
                    "The 1024-question training subset is sampled from; it is not fully traversed in 100 steps.",
                    "Each checkpoint is evaluated on the same 100 questions with one sampled answer each.",
                    "Single timing trial per mode/checkpoint; finite-sample accuracy differences are not proof of distribution changes.",
                    "Acceptance and speedup reflect this short LoRA run, not an arbitrary amount of policy drift.",
                    "Speculative decoding is evaluated after training and does not accelerate this GRPO training run.",
                ]}
    destination = ROOT / "benchmarks/rtx5070-grpo"
    write_json(destination / "summary.json", exported)
    write_json(destination / "training-summary.json", training)
    write_json(destination / "checkpoint-summary.json", dict(
        staleness, status="complete", completed_steps=[entry["step"] for entry in audited_rows]))
    shutil.copyfile(training_dir / "reward.png", destination / "reward.png")
    shutil.copyfile(evaluation_dir / "comparison.png", destination / "comparison.png")
    plot_policy_drift(reward_points, destination / "policy-drift.png")
    print(json.dumps({"destination": str(destination), "rows": audited_rows, "reward_blocks": blocks}, indent=2))


if __name__ == "__main__":
    main()
