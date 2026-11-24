"""Matched batch-concurrency sweep on a single GPU."""

from pathlib import Path

from src.data import format_prompt, load_gsm8k
from src.experiments import (ExperimentRunError, fingerprint, read_json, record_provenance,
                             run_eval, write_json)


def plot_batch_sweep(summary, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    rows = summary["rows"]
    baseline = {r["batch_size"]: r["baseline_tokens_per_sec"] for r in rows}
    axes[0].plot(list(baseline), list(baseline.values()), marker="o", label="Baseline")
    for length in summary["draft_lengths"]:
        selected = [r for r in rows if r["draft_length"] == length]
        axes[0].plot([r["batch_size"] for r in selected], [r["specdec_tokens_per_sec"] for r in selected],
                     marker="o", label=f"Specdec, draft {length}")
        axes[1].plot([r["batch_size"] for r in selected], [r["speedup"] for r in selected],
                     marker="o", label=f"Draft {length}")
    axes[1].axhline(1, linestyle="--", color="gray", label="1.0x baseline")
    axes[0].set(ylabel="Generated tokens/sec", title="Total throughput")
    axes[1].set(ylabel="Speculative / baseline throughput", title="Speculative speedup")
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks(summary["batch_sizes"], labels=summary["batch_sizes"])
        axis.set_xlabel("Maximum concurrent sequences")
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle(f"Sampled batch sweep: {summary['n_prompts']} GSM8K questions\nBF16, T=1, probabilistic draft, optimized execution")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _make_summary(config, runs, question_hash):
    rows = []
    for batch in config["batch_sizes"]:
        baseline = runs.get(f"baseline_bs{batch}", {})
        if baseline.get("status") != "complete":
            continue
        for length in config["draft_lengths"]:
            spec = runs.get(f"specdec_g{length}_bs{batch}", {})
            if spec.get("status") != "complete":
                continue
            base, stats = baseline["stats"], spec["stats"]
            rows.append({"batch_size": batch, "draft_length": length,
                         "baseline_tokens_per_sec": base["tokens_per_sec"],
                         "specdec_tokens_per_sec": stats["tokens_per_sec"],
                         "speedup": stats["tokens_per_sec"] / base["tokens_per_sec"],
                         "mean_acceptance_length": stats["mean_acceptance_length"],
                         "acceptance_rate": stats["acceptance_rate"],
                         "baseline_accuracy": base["accuracy"], "specdec_accuracy": stats["accuracy"]})
    return {"n_prompts": config["n_prompts"], "batch_sizes": config["batch_sizes"],
            "draft_lengths": config["draft_lengths"], "questions_sha256": question_hash,
            "runs": runs, "rows": rows,
            "method": "Batch 1 uses individual calls; larger caps queue all prompts in one call. Warmup is excluded.",
            "latency_note": "mean_latency_s is amortized wall time per prompt for queued batches; see mean_request_latency_s for response latency."}


def run_sweep(config, root):
    root = Path(root)
    output = root / config["output_dir"]
    if any(isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in config["batch_sizes"]):
        raise ValueError("batch_sizes must contain positive integers")
    if not config["batch_sizes"] or not config["draft_lengths"]:
        raise ValueError("The sweep requires batch sizes and draft lengths")
    sources = ("run.py", "src/generate.py", "src/sweep.py", "src/experiments.py", "src/data.py",
               "src/reward.py", "src/metrics.py", "requirements.txt", "requirements-gpu-lock.txt")
    record_provenance(root, output, config, sources)
    examples = load_gsm8k("test", config["n_prompts"], config["seed"])
    expected = [(e["question"], e["answer"]) for e in examples]
    question_hash = fingerprint(expected)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["target_model"])
    lengths = [len(tokenizer.encode(format_prompt(e["question"], tokenizer), add_special_tokens=False)) for e in examples]
    required = max(lengths) + config["max_tokens"]
    if required > config["max_model_len"]:
        raise RuntimeError(f"Longest prompt + output needs {required} tokens; increase max_model_len for all modes")
    write_json(output / "prompt-lengths.json", {"max_prompt_tokens": max(lengths), "max_required_tokens": required,
                                              "questions_sha256": question_hash})
    runs = {}
    summary_path = output / "summary.json"
    common = {k: v for k, v in config.items() if k not in (
        "batch_sizes", "draft_lengths", "draft_model", "draft_sample_method", "output_dir")}
    for batch in config["batch_sizes"]:
        for length in (0, *config["draft_lengths"]):
            label = f"specdec_g{length}_bs{batch}" if length else f"baseline_bs{batch}"
            directory = output / label
            settings = dict(common, batch_size=batch, max_num_seqs=batch, warmup_requests=batch,
                            label=label, results_path=str(directory / "results.json"))
            if length:
                settings.update(draft_model=config["draft_model"], num_speculative_tokens=length,
                                draft_sample_method=config.get("draft_sample_method", "probabilistic"))
            try:
                record_provenance(root, output, config, sources)
                record = run_eval(root, directory, settings)
                if [(e["question"], e["answer"]) for e in record["examples"]] != expected:
                    raise RuntimeError(f"Prompt/gold alignment changed in {label}")
                runs[label] = {"status": "complete", "stats": record["stats"],
                               "archive": str(directory / "outputs.json")}
            except ExperimentRunError as error:
                runs[label] = {"status": "skipped_memory" if error.is_memory_error else "failed",
                               "reason": str(error), "log": str(error.log_path)}
                write_json(summary_path, _make_summary(config, runs, question_hash))
                if not error.is_memory_error:
                    raise
                print(f"Skipping {label}: insufficient GPU memory; details in {error.log_path}", flush=True)
            summary = _make_summary(config, runs, question_hash)
            write_json(summary_path, summary)
            if summary["rows"]:
                plot_batch_sweep(summary, output / "comparison.png")
    print("Batch sweep finished", flush=True)
    print(summary_path, flush=True)
    return 0
