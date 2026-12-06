"""Command-line entry point: one target per experiment, each driven by a JSON config."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from src.check import check_correctness
from src.data import format_prompt, load_gsm8k
from src.experiments import write_json
from src.generate import DRAFT_CONFIG_KEYS, run_generation
from src.metrics import plot_comparison, save_results
from src.reward import reward


ROOT = Path(__file__).resolve().parent

# Target -> default config. Every target except test and plot takes --config.
DEFAULT_CONFIGS = {
    "eval": "config/baseline.json",
    "check": "config/specdec.json",
    "sweep": "config/sweep.json",
    "train_grpo": "config/grpo.json",
    "staleness": "config/staleness.json",
    "acceptance": "config/selfspec_acceptance_drift.json",
    "draftcost": "config/selfspec_cost_adapted.json",
}
TARGETS = ("test", "plot", *DEFAULT_CONFIGS)
# Targets that store their own archives and so reject --outputs.
STUDIES = ("sweep", "train_grpo", "staleness", "acceptance", "draftcost")


def _evaluate(config: dict, outputs: Path | None) -> int:
    """Generate on held-out GSM8K, with speculative decoding if draft_model is set."""
    examples = load_gsm8k("test", config["n_prompts"], config["seed"])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["target_model"])
    prompts = [format_prompt(example["question"], tokenizer) for example in examples]
    completions, stats = run_generation(prompts, config)
    stats["accuracy"] = sum(
        reward(completion, example["answer"])
        for completion, example in zip(completions, examples, strict=True)
    ) / len(examples)

    if outputs is not None:
        outputs.parent.mkdir(parents=True, exist_ok=True)
        outputs.write_text(json.dumps({
            "config": config, "stats": stats,
            "runtime": {"VLLM_BATCH_INVARIANT": os.environ.get("VLLM_BATCH_INVARIANT", "0")},
            "examples": [dict(example, completion=completion)
                         for example, completion in zip(examples, completions, strict=True)],
        }, indent=2), encoding="utf-8")
    save_results(stats, str(ROOT / config["results_path"]))
    print(json.dumps(stats, indent=2))
    return 0


def _check(config: dict, outputs: Path | None) -> int:
    """Compare greedy baseline and speculative outputs; exit 1 on any difference."""
    prompts = json.loads((ROOT / "config/check.json").read_text(encoding="utf-8"))["prompts"]
    # Exact greedy checks need consistent arithmetic across decode shapes.
    previous = os.environ.get("VLLM_BATCH_INVARIANT")
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    print("Greedy correctness check: VLLM_BATCH_INVARIANT=1", flush=True)
    try:
        return int(check_correctness(prompts, config, report_path=str(outputs) if outputs else None) > 0)
    finally:
        if previous is None:
            os.environ.pop("VLLM_BATCH_INVARIANT", None)
        else:
            os.environ["VLLM_BATCH_INVARIANT"] = previous


def _measure_draft_cost(config: dict) -> int:
    """Time the target and each candidate draft as standalone vLLM models.

    Each model runs ``eval`` in its own child process (so GPU memory is
    released between runs) on the same prompts and settings. The draft cost
    ratio c is target tokens/sec divided by draft tokens/sec, i.e. draft time
    per token relative to the target. Drafts marked ``use_lora`` also serve
    ``lora_adapter``; the target always serves it when set.
    """
    adapter = config.get("lora_adapter")
    base = {key: value for key, value in config["target"].items() if key != "lora_adapter"}
    if any(key in base for key in DRAFT_CONFIG_KEYS):
        raise ValueError("draftcost target settings must not contain draft settings")
    runs = {"target": dict(base, **({"lora_adapter": adapter} if adapter else {}))}
    for name, draft in config["drafts"].items():
        if name == "target":
            raise ValueError("'target' is reserved; rename that draft")
        run_config = dict(base, target_model=draft["model"])
        if "quantization" in draft:
            run_config["quantization"] = draft["quantization"]
        if draft.get("use_lora"):
            if adapter:
                run_config["lora_adapter"] = adapter
            else:
                print(f"{name}: no lora_adapter configured; timing without LoRA.", flush=True)
        runs[name] = run_config

    output = ROOT / config["results_path"]
    directory = output.with_suffix("")
    stats, failures, cost_ratio = {}, {}, {}
    for name, run_config in runs.items():
        case = directory / name
        if case.parent != directory or name in ("", ".", "..") or "/" in name or "\\" in name:
            raise ValueError(f"Invalid draft cost run name: {name}")
        run_config = dict(run_config, results_path=str(case / "results.json"))
        config_path, archive, log = (case / item for item in ("config.json", "outputs.json", "stdout.log"))
        completed = False
        if archive.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != run_config:
                raise RuntimeError(f"Draft cost settings changed for {name}. Choose a new results_path.")
            completed = (case / "complete.json").exists()
        if not completed:
            write_json(config_path, run_config)
            print(f"Draft cost: timing {name} ({run_config['target_model']}), see {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(
                    [sys.executable, str(ROOT / "run.py"), "eval", "--config", str(config_path),
                     "--outputs", str(archive)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                )
            if result.returncode:
                failures[name] = {"exit_code": result.returncode, "log": str(log.relative_to(ROOT))}
            else:
                write_json(case / "complete.json", {"status": "complete"})
        if name not in failures:
            stats[name] = json.loads(archive.read_text(encoding="utf-8"))["stats"]
        if "target" in stats:
            target_tps = stats["target"]["tokens_per_sec"]
            cost_ratio = {key: target_tps / record["tokens_per_sec"]
                          for key, record in stats.items() if key != "target"}
        write_json(output, {"config": config, "stats": stats, "cost_ratio": cost_ratio, "failures": failures})
        if name == "target" and name in failures:
            return failures[name]["exit_code"]
    print("Draft cost ratio c (draft time per token / target time per token):")
    print(json.dumps(cost_ratio, indent=2))
    print(f"Saved to {output}")
    return 0


def _run_study(target: str, config: dict) -> int:
    if target == "sweep":
        from src.sweep import run_sweep
        return run_sweep(config, ROOT)
    if target == "train_grpo":
        from src.train_grpo import run_training
        return run_training(config, ROOT)
    if target == "staleness":
        from src.staleness import run_staleness
        return run_staleness(config, ROOT)
    if target == "acceptance":
        from src.selfspec import run_acceptance_study
        run_acceptance_study(config, root=ROOT)
        return 0
    return _measure_draft_cost(config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", choices=TARGETS)
    parser.add_argument("--config", type=Path, help="JSON config, relative to the repo root")
    parser.add_argument("--outputs", type=Path, help="eval/check: save completions and settings as JSON")
    args = parser.parse_args(argv)
    target = args.target
    if target is None:
        parser.print_help()
        return 0
    if args.config and target not in DEFAULT_CONFIGS:
        parser.error(f"{target} takes no --config")
    if args.outputs and target not in ("eval", "check"):
        parser.error("--outputs applies only to eval and check")

    if target == "test":
        return subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT).returncode
    try:
        if target == "plot":
            results_path = ROOT / "results/results.json"
            if not results_path.exists():
                raise RuntimeError("No results/results.json found. Run eval before plotting.")
            plot_comparison(str(results_path), str(ROOT / "results/comparison.png"))
            return 0

        config_path = ROOT / (args.config or DEFAULT_CONFIGS[target])
        config = json.loads(config_path.read_text(encoding="utf-8"))
        outputs = ROOT / args.outputs if args.outputs else None
        if target == "eval":
            return _evaluate(config, outputs)
        if target == "check":
            return _check(config, outputs)
        return _run_study(target, config)
    except (NotImplementedError, RuntimeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

