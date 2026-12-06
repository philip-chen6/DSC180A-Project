"""Dispatch capstone targets using JSON configs and src functions."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from src.check import check_correctness
from src.data import format_prompt, load_gsm8k
from src.experiments import write_json
from src.generate import DRAFT_CONFIG_KEYS, run_generation
from src.metrics import plot_comparison, save_results
from src.reward import reward


ROOT = Path(__file__).resolve().parent
TARGETS = ("baseline", "specdec", "baseline_sample", "specdec_sample",
           "eval", "eval_sample", "plot", "test", "check",
           "train", "acceptance", "draftcost", "sweep", "train_grpo", "staleness")

# Self-speculation targets and their default configs. They manage their own
# models (training, teacher-forced acceptance, or child vLLM timing runs).
STUDY_CONFIGS = {
    "train": "config/train_grpo.json",
    "acceptance": "config/selfspec_acceptance.json",
    "draftcost": "config/selfspec_cost.json",
}


def _evaluate_sampled_pair(baseline_path: Path, specdec_path: Path,
                           outputs_path: Path | None) -> int:
    """Score matched sampled configs in separate, sequential GPU processes."""
    configs = {}
    for mode, path in (("baseline_sample", baseline_path), ("specdec_sample", specdec_path)):
        configs[mode] = json.loads(path.read_text(encoding="utf-8"))
    baseline = configs["baseline_sample"]
    speculative = configs["specdec_sample"]
    if "draft_model" in baseline or "draft_model" not in speculative:
        raise ValueError("eval_sample requires a baseline config and a speculative config")
    if baseline["temperature"] <= 0 or speculative["temperature"] <= 0:
        raise ValueError("eval_sample requires positive sampling temperatures")
    expected_baseline = {key: value for key, value in speculative.items()
                         if key not in DRAFT_CONFIG_KEYS}
    expected_baseline.setdefault("top_p", 1.0)
    if dict(baseline, top_p=baseline.get("top_p", 1.0)) != expected_baseline:
        raise ValueError("Sampled evaluation configs must match except for draft settings")

    records = {}
    with TemporaryDirectory(prefix="specdec-sample-eval-") as directory:
        for mode, path in (("baseline_sample", baseline_path), ("specdec_sample", specdec_path)):
            archive = Path(directory) / f"{mode}.json"
            print(f"Sampled evaluation: running {mode}", flush=True)
            result = subprocess.run(
                [sys.executable, str(ROOT / "run.py"), "eval", "--config", str(path),
                 "--outputs", str(archive)], cwd=ROOT,
            )
            if result.returncode:
                print(f"{mode} evaluation failed; sampled evaluation aborted.", file=sys.stderr)
                return result.returncode
            record = json.loads(archive.read_text(encoding="utf-8"))
            if record["stats"]["config"] != mode or record["stats"]["accuracy"] is None:
                raise RuntimeError(f"{mode} did not return a labeled accuracy record")
            records[mode] = record
    if outputs_path is not None:
        outputs_path.parent.mkdir(parents=True, exist_ok=True)
        outputs_path.write_text(json.dumps({"runs": records}, indent=2), encoding="utf-8")
    print("Sampled accuracy comparison (finite samples may differ):")
    print(json.dumps({mode: record["stats"]["accuracy"] for mode, record in records.items()}, indent=2))
    return 0


def _measure_draft_cost(config: dict) -> int:
    """Time the target and each candidate draft as standalone vLLM models.

    Each model runs the ``baseline`` target in its own child process (so GPU
    memory is released between runs) on the same prompts and settings. The
    draft cost ratio c is target tokens/sec divided by draft tokens/sec, i.e.
    draft time per token relative to the target. Drafts marked ``use_lora``
    also serve ``lora_adapter``, as in the proposed self-speculative draft; the
    target always serves it when set, matching the policy being accelerated.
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
                    [sys.executable, str(ROOT / "run.py"), "baseline", "--config", str(config_path),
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


def _run_study(target: str, config_path: Path) -> int:
    """Dispatch the training, acceptance, and draft-cost targets."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if target == "train":
        from src.train_grpo import train_grpo

        train_grpo(dict(config, output_dir=str(ROOT / config["output_dir"])))
        return 0
    if target == "acceptance":
        from src.selfspec import run_acceptance_study

        run_acceptance_study(config, root=ROOT)
        return 0
    return _measure_draft_cost(config)


# Load the selected config and call the corresponding library functions.
def main(argv: list[str] | None = None) -> int:
    """Run one benchmark, evaluation, plotting, or validation target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", choices=TARGETS)
    parser.add_argument("--config", type=Path, help="JSON config, relative to the repo root")
    parser.add_argument("--outputs", type=Path, help="Save exact completions and run settings as JSON")
    parser.add_argument("--baseline-config", type=Path, help="Baseline config for eval_sample")
    parser.add_argument("--specdec-config", type=Path, help="Speculative config for eval_sample")
    args = parser.parse_args(argv)
    if args.target is None:
        parser.print_help()
        return 0
    target = args.target
    if target == "eval_sample" and args.config:
        parser.error("eval_sample uses --baseline-config and --specdec-config")
    if target != "eval_sample" and (args.baseline_config or args.specdec_config):
        parser.error("--baseline-config and --specdec-config apply only to eval_sample")
    if args.config and target in ("plot", "test"):
        parser.error("--config applies to generation, eval, and check")
    if args.outputs and target in ("plot", "test", *STUDY_CONFIGS):
        parser.error("--outputs applies to generation, eval, and check")
    if target == "test":
        return subprocess.run(
            [sys.executable, "-m", "pytest"], cwd=ROOT
        ).returncode

    try:
        if target in ("sweep", "train_grpo", "staleness"):
            if args.outputs:
                parser.error(f"{target} stores archives under its configured output directories")
            if target == "sweep":
                from src.sweep import run_sweep as operation
            elif target == "train_grpo":
                from src.train_grpo import run_training as operation
            else:
                from src.staleness import run_staleness as operation
            default_config = "grpo" if target == "train_grpo" else target
            config_path = ROOT / (args.config or Path(f"config/{default_config}.json"))
            return operation(json.loads(config_path.read_text(encoding="utf-8")), ROOT)
        if target == "eval_sample":
            return _evaluate_sampled_pair(
                ROOT / (args.baseline_config or Path("config/baseline_sample.json")),
                ROOT / (args.specdec_config or Path("config/specdec_sample.json")),
                ROOT / args.outputs if args.outputs else None,
            )
        if target == "plot":
            results_path = ROOT / "results/results.json"
            if not results_path.exists():
                raise RuntimeError("No results/results.json found. Run a benchmark that writes it before plotting.")
            print(f"Plot input: {results_path}")
            plot_comparison(
                str(results_path),
                str(ROOT / "results/comparison.png"),
            )
            return 0

        if target in STUDY_CONFIGS:
            return _run_study(target, ROOT / (args.config or Path(STUDY_CONFIGS[target])))

        config_name = {"check": "specdec", "eval": "baseline"}.get(target, target)
        config_path = ROOT / args.config if args.config else ROOT / "config" / f"{config_name}.json"
        with config_path.open() as file:
            config = json.load(file)
        if target in ("baseline", "baseline_sample") and "draft_model" in config:
            raise ValueError("baseline requires a config without draft_model")
        if target in ("specdec", "specdec_sample") and "draft_model" not in config:
            raise ValueError("specdec requires a config with draft_model")
        if target in ("baseline_sample", "specdec_sample") and config["temperature"] <= 0:
            raise ValueError(f"{target} requires a positive sampling temperature")

        if target == "check":
            with (ROOT / "config/check.json").open() as file:
                prompts = json.load(file)["prompts"]
            report_path = str(ROOT / args.outputs) if args.outputs else None
            # Exact greedy checks need consistent arithmetic across decode shapes.
            previous = os.environ.get("VLLM_BATCH_INVARIANT")
            os.environ["VLLM_BATCH_INVARIANT"] = "1"
            print("Greedy correctness check: VLLM_BATCH_INVARIANT=1", flush=True)
            try:
                return int(check_correctness(prompts, config, report_path=report_path) > 0)
            finally:
                if previous is None:
                    os.environ.pop("VLLM_BATCH_INVARIANT", None)
                else:
                    os.environ["VLLM_BATCH_INVARIANT"] = previous

        examples = load_gsm8k("test", config["n_prompts"], config["seed"])

        # Load the tokenizer only after data loading is implemented.
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config["target_model"])
        prompts = [format_prompt(example["question"], tokenizer) for example in examples]
        completions, stats = run_generation(prompts, config)

        if target == "eval":
            stats["accuracy"] = sum(
                reward(completion, example["answer"])
                for completion, example in zip(completions, examples, strict=True)
            ) / len(examples)

        if args.outputs:
            output_path = ROOT / args.outputs
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps({
                "config": config, "stats": stats,
                "runtime": {"VLLM_BATCH_INVARIANT": os.environ.get("VLLM_BATCH_INVARIANT", "0")},
                "examples": [dict(example, completion=completion)
                             for example, completion in zip(examples, completions, strict=True)],
            }, indent=2), encoding="utf-8")
        save_results(stats, str(ROOT / config["results_path"]))
        print(json.dumps(stats, indent=2))
        return 0
    except (NotImplementedError, RuntimeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
