"""Merge LoRA policy checkpoints and benchmark a fixed, revision-pinned draft."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from src.data import load_gsm8k
from src.experiments import fingerprint, read_json, record_provenance, run_eval, write_json


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_merge_path(path, merged_root):
    path, merged_root = Path(path).resolve(), Path(merged_root).resolve()
    if (path == merged_root or not path.is_relative_to(merged_root)
            or not path.name.startswith("step-") or not path.name[5:].isdigit()):
        raise ValueError(f"Merged-model path must be a checkpoint subdirectory of {merged_root}")
    return path


def merge_adapter(job):
    """CPU-only worker; exiting releases base/merged weights before GPU benchmarking."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    target = validate_merge_path(job["merged_dir"], job["merged_root"])
    adapter_file = Path(job["adapter_dir"]) / "adapter_model.safetensors"
    adapter_hash = file_hash(adapter_file)
    expected = {"base_model": job["base_model"], "base_revision": job["base_revision"],
                "adapter_sha256": adapter_hash, "step": job["step"]}
    if (target / "merge-manifest.json").exists():
        if read_json(target / "merge-manifest.json") != expected:
            raise RuntimeError(f"Existing merged checkpoint differs: {target}")
        return
    base = AutoModelForCausalLM.from_pretrained(
        job["base_model"], revision=job["base_revision"], dtype=torch.bfloat16,
        device_map={"": "cpu"}, low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, job["adapter_dir"], is_trainable=False)
    model = model.merge_and_unload(safe_merge=True)
    model.save_pretrained(target, safe_serialization=True, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(job["base_model"], revision=job["base_revision"])
    tokenizer.save_pretrained(target)
    write_json(target / "merge-manifest.json", expected)


def ensure_disk_space(root, merged_root, reserve_gib, model_gib):
    """Remove only our already-benchmarked merged models, and only if space is tight."""
    merged_root = Path(merged_root)
    merged_root.mkdir(parents=True, exist_ok=True)
    deleted = []
    required = (reserve_gib + model_gib) * 2**30
    for candidate in sorted(merged_root.glob("step-*")):
        if shutil.disk_usage(root).free >= required:
            break
        if (candidate / "benchmark-complete.json").exists() and (candidate / "merge-manifest.json").exists():
            checked = validate_merge_path(candidate, merged_root)
            shutil.rmtree(checked)
            deleted.append(str(checked))
    if shutil.disk_usage(root).free < required:
        raise RuntimeError(f"Not enough disk space to merge another policy; need {reserve_gib + model_gib} GiB free")
    return deleted


def comparison_row(step, baseline, speculative):
    base, spec = baseline["stats"], speculative["stats"]
    return {"step": step, "baseline_tokens_per_sec": base["tokens_per_sec"],
            "specdec_tokens_per_sec": spec["tokens_per_sec"],
            "speedup": spec["tokens_per_sec"] / base["tokens_per_sec"],
            "mean_acceptance_length": spec["mean_acceptance_length"],
            "acceptance_rate": spec["acceptance_rate"],
            "baseline_accuracy": base["accuracy"], "specdec_accuracy": spec["accuracy"]}


def plot_staleness(summary, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    rows = summary["rows"]
    steps = [r["step"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(steps, [r["mean_acceptance_length"] for r in rows], marker="o")
    axes[0, 0].set(ylabel="Mean accepted length (incl. correction)", ylim=(1, summary["draft_length"] + 1), title="Acceptance length")
    axes[0, 1].plot(steps, [100 * r["acceptance_rate"] for r in rows], marker="o", color="tab:orange")
    axes[0, 1].set(ylabel="Accepted draft tokens (%)", ylim=(0, 100), title="Acceptance rate")
    axes[1, 0].plot(steps, [r["speedup"] for r in rows], marker="o", color="tab:green")
    axes[1, 0].axhline(1, linestyle="--", color="gray")
    axes[1, 0].set(ylabel="Speculative / baseline throughput", ylim=(0, max(1.6, max(r["speedup"] for r in rows) * 1.1)), title="Speculative speedup")
    for key, label in (("baseline_accuracy", "Baseline"), ("specdec_accuracy", "Speculative")):
        axes[1, 1].plot(steps, [100 * r[key] for r in rows], marker="o", label=label)
    axes[1, 1].set(ylabel="Numeric correctness (%)", ylim=(0, 100), title="Sampled test accuracy")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.set_xlabel("GRPO optimizer step")
        axis.set_xticks(summary["steps"])
        axis.grid(alpha=0.2)
    fig.suptitle(f"Fixed draft vs trained policy: {summary['n_prompts']} fixed GSM8K test questions\nDraft length {summary['draft_length']}, BF16, T=1, concurrency {summary['batch_size']}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_staleness(config, root):
    root = Path(root)
    output, training = root / config["output_dir"], root / config["training_dir"]
    merged_root = (root / config["merged_dir"]).resolve()
    if not merged_root.is_relative_to((root / "models").resolve()):
        raise ValueError("merged_dir must stay inside this repository's ignored models directory")
    manifest = read_json(training / "training-manifest.json")
    if not (root / config["training_results_dir"] / "summary.json").exists():
        raise RuntimeError("Training must complete before the staleness benchmark")
    sources = ("run.py", "src/generate.py", "src/staleness.py", "src/experiments.py", "src/data.py", "src/reward.py")
    record_provenance(root, output, config, sources)
    for step in config["steps"]:
        if not (training / f"checkpoint-{step}/adapter_model.safetensors").exists():
            raise RuntimeError(f"Missing adapter checkpoint {step}")
    from huggingface_hub import snapshot_download
    draft_snapshot = Path(snapshot_download(config["draft_model"], revision=config["draft_revision"], local_files_only=True))
    draft_hashes = {p.name: file_hash(p) for p in draft_snapshot.glob("*.safetensors")}
    if not draft_hashes:
        raise RuntimeError("Pinned draft snapshot has no model weights")
    expected = [(e["question"], e["answer"]) for e in load_gsm8k("test", config["n_prompts"], config["seed"])]
    rows, cleanup = [], []
    summary = {"steps": config["steps"], "n_prompts": config["n_prompts"],
               "batch_size": config["batch_size"], "draft_length": config["num_speculative_tokens"],
               "base_model": manifest["model"], "base_revision": manifest["model_revision"],
               "draft_model": config["draft_model"], "draft_revision": config["draft_revision"],
               "draft_weight_sha256": draft_hashes, "questions_sha256": fingerprint(expected),
               "rows": rows, "cleaned_merged_models": cleanup,
               "initial_free_disk_gib": shutil.disk_usage(root).free / 2**30}
    for step in config["steps"]:
        record_provenance(root, output, config, sources)
        cleanup.extend(ensure_disk_space(root, merged_root, config["min_free_disk_gib"], config["model_space_gib"]))
        step_output, merged = output / f"step-{step}", merged_root / f"step-{step}"
        job = {"base_model": manifest["model"], "base_revision": manifest["model_revision"],
               "adapter_dir": str(training / f"checkpoint-{step}"), "merged_root": str(merged_root),
               "merged_dir": str(merged), "step": step}
        write_json(step_output / "merge-job.json", job)
        print(f"Staleness: merging adapter step {step}; free disk {shutil.disk_usage(root).free / 2**30:.1f} GiB", flush=True)
        with (step_output / "merge.log").open("w") as stream:
            result = subprocess.run([sys.executable, "-m", "src.staleness", "merge", str(step_output / "merge-job.json")],
                                    cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Merge failed for step {step}; see {step_output / 'merge.log'}")
        common = {k: config[k] for k in ("temperature", "top_p", "max_tokens", "n_prompts", "seed", "batch_size",
                                        "gpu_memory_utilization", "max_model_len", "max_num_batched_tokens", "warmup_tokens")}
        common.update(target_model=str(merged), max_num_seqs=config["batch_size"],
                      warmup_requests=config["batch_size"], enable_prefix_caching=True, enforce_eager=False)
        records = {}
        for mode in ("baseline", "specdec"):
            directory = step_output / mode
            settings = dict(common, label=f"{mode}_step{step}", results_path=str(directory / "results.json"))
            if mode == "specdec":
                settings.update(draft_model=str(draft_snapshot), draft_sample_method="probabilistic",
                                num_speculative_tokens=config["num_speculative_tokens"])
            record = run_eval(root, directory, settings)
            if [(e["question"], e["answer"]) for e in record["examples"]] != expected:
                raise RuntimeError(f"Test prompts changed at step {step}")
            records[mode] = record
        rows.append(comparison_row(step, records["baseline"], records["specdec"]))
        write_json(merged / "benchmark-complete.json", {"step": step, "archives": str(step_output)})
        write_json(output / "summary.json", summary)
        plot_staleness(summary, output / "comparison.png")
    if {p.name: file_hash(p) for p in draft_snapshot.glob("*.safetensors")} != draft_hashes:
        raise RuntimeError("Fixed draft weights changed during checkpoint evaluation")
    summary["final_free_disk_gib"] = shutil.disk_usage(root).free / 2**30
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "merge":
        raise SystemExit("Usage: python -m src.staleness merge <job.json>")
    merge_adapter(read_json(sys.argv[2]))
