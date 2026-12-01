"""Audit completed experiment archives and publish compact statistics."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiments import fingerprint, read_json, validate_archive, write_json
from src.reward import reward
from src.staleness import file_hash

DESTINATION = ROOT / "benchmarks/rtx5070-grpo-drift"


def audit_drift(directory, stem):
    summary = read_json(directory / "summary.json")
    config = summary["provenance"]["config"]
    assert summary["complete"] and [row["step"] for row in summary["rows"]] == config["steps"]
    assert all(summary["rows"][0][item] == 0 for item in ("mean_kl", "mean_tv", "sum_ba_frobenius"))
    archived = {}
    for row in summary["rows"]:
        path = directory / f"step-{row['step']}.json"
        archive = read_json(path)
        assert archive["questions_sha256"] == summary["questions_sha256"]
        per_sequence = archive["per_sequence"]
        tokens = [len(seq) for seq in archive["completion_token_ids"]]
        assert len(tokens) == row["n_sequences"] == config["n_prompts"]
        assert tokens == [record["completion_tokens"] for record in per_sequence]
        assert sum(tokens) == row["n_tokens"]
        for metric in ("kl", "tv"):
            expected = sum(sample[f"{metric}_sum"] for sample in per_sequence) / sum(tokens)
            assert math.isclose(row[f"mean_{metric}"], expected, abs_tol=1e-12)
            assert math.isfinite(expected) and expected >= -1e-7
        assert row["mean_tv"] <= 1
        if row["step"]:
            layers = archive["norms"]["layers"]
            adapter = ROOT / config["adapter_dir"] / f"checkpoint-{row['step']}" / "adapter_model.safetensors"
            assert file_hash(adapter) == archive["adapter_sha256"]
            assert math.isclose(sum(item["ba_frobenius"] for item in layers), row["sum_ba_frobenius"])
            expected = sum(item["delta_frobenius"] for item in layers) / sum(item["base_frobenius"] for item in layers)
            assert math.isclose(expected, row["relative_lora_update"])
        archived[str(path.relative_to(ROOT))] = file_hash(path)
    write_json(DESTINATION / f"{stem}.json", dict(summary, archive_sha256=archived))
    shutil.copyfile(directory / "drift.png", DESTINATION / f"{stem}.png")


def audit_cost(directory="grpo-drift-cost", stem="draft-cost"):
    root = ROOT / "results" / directory
    summary = read_json(root / "draft_cost.json")
    assert set(summary["stats"]) | set(summary["failures"]) == {"target", *summary["config"]["drafts"]}
    shared_examples = None
    runtimes = {}
    for name, stats in summary["stats"].items():
        record = read_json(root / f"draft_cost/{name}/outputs.json")
        assert stats == record["stats"]
        assert math.isclose(stats["tokens_per_sec"], stats["generated_tokens"] / stats["wall_time_s"])
        examples = [(row["question"], row["answer"]) for row in record["examples"]]
        if shared_examples is None:
            shared_examples = examples
        assert examples == shared_examples
        if name != "target":
            assert math.isclose(summary["cost_ratio"][name], summary["stats"]["target"]["tokens_per_sec"] / stats["tokens_per_sec"])
        log = root / f"draft_cost/{name}/stdout.log"
        lines = log.read_text().splitlines()
        engine = next(line for line in lines if "Initializing a V1 LLM engine" in line)
        runtimes[name] = {
            "dtype": re.search(r"dtype=torch\.(\w+)", engine).group(1),
            "quantization": re.search(r", quantization=(\w+)", engine).group(1),
            "marlin": any("Using MarlinLinearKernel" in line for line in lines),
            "log_sha256": file_hash(log),
        }
    for failure in summary["failures"].values():
        path = ROOT / failure["log"]
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        failure["error_lines"] = [line.strip() for line in lines
                                  if any(key in line for key in ("Error:", "Exception:", "HTTPError"))][-12:]
        failure["log_sha256"] = file_hash(path)
    write_json(DESTINATION / f"{stem}.json", dict(summary, runtimes=runtimes))


def audit_filter():
    selection = read_json(ROOT / "data/gsm8k_train_mixed.json")
    config = selection["config"]
    directory = ROOT / config["archive_dir"]
    assert selection["complete"] and selection["split"] == "train"
    counts, ids, kept, total_tokens = Counter(), set(), {}, 0
    n = config["num_generations"]
    for path in sorted(directory.glob("chunk-*.json")):
        for row in read_json(path)["records"]:
            assert row["index"] not in ids and len(row["completions"]) == n
            ids.add(row["index"])
            scores = [reward(item["text"], row["answer"]) for item in row["completions"]]
            assert scores == [item["reward"] for item in row["completions"]]
            correct = int(sum(scores))
            total_tokens += sum(item["tokens"] for item in row["completions"])
            counts[str(correct)] += 1
            if 0 < correct < n:
                kept[row["index"]] = correct
    assert len(ids) == config["n_candidates"] == selection["processed"]
    assert total_tokens == selection["generated_tokens"] and counts == selection["reward_histogram"]
    assert kept == {row["index"]: row["correct"] for row in selection["questions"]}
    assert len(kept) == selection["retained"]
    from datasets import load_dataset
    from src.training_subset import load_mixed_train_subset

    train_rows = load_mixed_train_subset(ROOT / "data/gsm8k_train_mixed.json")
    test_rows = load_dataset("openai/gsm8k", "main", split="test")
    overlap = {row["question"] for row in train_rows} & {row["question"].strip() for row in test_rows}
    assert not overlap and len(train_rows) == selection["retained"]
    write_json(DESTINATION / "filter-summary.json",
               dict({k: v for k, v in selection.items() if k != "questions"},
                    exact_test_question_overlap=len(overlap), test_rows_checked=len(test_rows)))


def audit_training(directory, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = read_json(directory / "summary.json")
    points = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    traces = [{k: row[k] for k in ("step", "reward", "reward_std", "frac_reward_zero_std", "kl",
                                  "grad_norm", "loss", "completions/clipped_ratio", "completions/mean_length")
               if k in row} for row in points if "reward" in row]
    count = out["config"]["max_steps"]
    assert out["completed_steps"] == count
    assert [item["step"] for item in traces] == list(range(1, count + 1))
    assert all(0 <= item["reward"] <= 1 and 0 <= item["frac_reward_zero_std"] <= 1
               and math.isfinite(item["grad_norm"]) and math.isfinite(item["loss"]) for item in traces)
    assert out["adapter_sha256"]["0"] != out["adapter_sha256"][str(count)]
    times = read_json(directory / "step-times.json")
    assert [row["step"] for row in times] == list(range(1, count + 1))
    assert all(math.isfinite(row["wall_time_s"]) and row["wall_time_s"] > 0 for row in times)
    policy_hashes, reference_hashes = {}, {}
    for step in out["checkpoint_steps"]:
        root = ROOT / out["config"]["output_dir"] / f"checkpoint-{step}"
        policy_hashes[str(step)] = file_hash(root / "adapter_model.safetensors")
        reference = root / "ref/adapter_model.safetensors"
        if reference.is_file():
            reference_hashes[str(step)] = file_hash(reference)
        if step:
            assert read_json(root / "trainer_state.json")["global_step"] == step
    assert all(policy_hashes[step] == digest for step, digest in out["adapter_sha256"].items())
    if reference_hashes:
        assert reference_hashes.keys() == policy_hashes.keys()
        assert set(reference_hashes.values()) == {policy_hashes["0"]}
    diagnostics = {"mean_reward": statistics.mean(row["reward"] for row in traces),
                   "first_10_reward": statistics.mean(row["reward"] for row in traces[:10]),
                   "last_10_reward": statistics.mean(row["reward"] for row in traces[-10:]),
                   "mean_zero_variance_fraction": statistics.mean(row["frac_reward_zero_std"] for row in traces),
                   "mean_logged_kl": statistics.mean(row.get("kl", 0.0) for row in traces),
                   "mean_clipped_fraction": statistics.mean(row["completions/clipped_ratio"] for row in traces),
                   "sum_committed_step_wall_time_s": sum(row["wall_time_s"] for row in times)}
    replay_path = directory / "resume-replay-audit.json"
    resume = read_json(replay_path) if replay_path.is_file() else None
    if resume is not None:
        expected_replay = list(range(resume["resume_from"] + 1, resume["last_logged_before_pause"] + 1))
        assert [row["step"] for row in resume["replayed"]] == expected_replay
        assert all(row["kl"] > 0 for row in resume["replayed"])
    interrupted_path = directory / "interrupted-at-160/resume.json"
    interrupted = read_json(interrupted_path) if interrupted_path.is_file() else None
    if interrupted is not None:
        step = interrupted["resume_from_step"]
        assert policy_hashes[str(step)] == interrupted["checkpoint_policy_sha256"]
        prior = read_json(interrupted_path.parent / "progress.json")
        assert prior["step"] == interrupted["last_logged_step"]
        interrupted["first_replayed_rollout_kl"] = traces[step]["kl"]
        interrupted["previous_rollout_kl"] = next(
            row["kl"] for row in prior["metrics"] if row["step"] == step + 1 and "kl" in row)
    paused_path = directory / "paused-at-350/resume.json"
    paused = read_json(paused_path) if paused_path.is_file() else None
    if paused is not None:
        step = paused["resume_from_step"]
        assert paused["last_logged_step"] == step
        assert policy_hashes[str(step)] == paused["checkpoint_policy_sha256"]
    write_json(DESTINATION / f"{stem}.json",
               dict(out, diagnostics=diagnostics, metrics=traces,
                    step_times=times, resume_replay=resume, unexpected_interruption_resume=interrupted,
                    scheduled_pause_resume=paused,
                    checkpoint_policy_sha256=policy_hashes, frozen_reference_sha256=reference_hashes,
                    provenance=read_json(directory / "provenance.json")))
    shutil.copyfile(directory / "reward.png", DESTINATION / f"{stem}-reward.png")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
    steps = [entry["step"] for entry in traces]
    for ax, key, label in zip(axes, ("reward", "frac_reward_zero_std"),
                              ("Mean numeric reward", "Fraction with identical rewards"), strict=True):
        values = [row[key] for row in traces]
        ax.plot(steps, values, alpha=0.35, label="Per-step")
        ax.plot(steps, [statistics.mean(values[max(0, i - 9):i + 1]) for i in range(len(values))],
                label="10-step moving mean")
        ax.set(ylabel=label, ylim=(-0.03, 1.03))
        ax.legend()
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Optimizer step")
    fig.tight_layout()
    fig.savefig(DESTINATION / f"{stem}-reward-and-signal.png", dpi=160)
    plt.close(fig)
    print(diagnostics)


def audit_staleness(directory_name="staleness-drift-1.5b", stem="vllm-checkpoints"):
    directory = ROOT / "results" / directory_name
    summary = read_json(directory / "summary.json")
    assert [row["step"] for row in summary["rows"]] == summary["steps"]
    inputs = None
    stats = {}
    archive_hashes = {}
    for row in summary["rows"]:
        for mode in ("baseline", "specdec"):
            case = directory / f"step-{row['step']}" / mode
            record = validate_archive(read_json(case / "outputs.json"), read_json(case / "config.json"))
            examples = [(entry["question"], entry["answer"]) for entry in record["examples"]]
            if inputs is None:
                inputs = examples
            assert inputs == examples
            assert row[f"{mode}_tokens_per_sec"] == record["stats"]["tokens_per_sec"]
            assert row[f"{mode}_accuracy"] == record["stats"]["accuracy"]
            if mode == "specdec":
                assert row["acceptance_rate"] == record["stats"]["acceptance_rate"]
                assert row["mean_acceptance_length"] == record["stats"]["mean_acceptance_length"]
            archive = case / "outputs.json"
            archive_hashes[str(archive.relative_to(ROOT))] = file_hash(archive)
            stats[record["stats"]["config"]] = record["stats"]
        assert math.isclose(row["speedup"], row["specdec_tokens_per_sec"] / row["baseline_tokens_per_sec"])
    write_json(DESTINATION / f"{stem}.json", dict(summary, runs=stats, archive_sha256=archive_hashes))
    shutil.copyfile(directory / "comparison.png", DESTINATION / f"{stem}.png")


def audit_acceptance():
    directory = ROOT / "results/grpo-drift-acceptance"
    summary = read_json(directory / "acceptance.json")
    config, rows = summary["config"], summary["records"]
    assert summary["complete"]
    recorded = {(row["step"], row["variant"]) for row in rows}
    missing = {failure["variant"]: failure["step"] for failure in summary["failures"]}
    expected = {(step, variant["name"]) for step in config["steps"] for variant in config["variants"]
                if step < missing.get(variant["name"], math.inf)}
    assert recorded == expected and len(recorded) == len(rows)
    for step in config["steps"]:
        archive = read_json(directory / f"rollouts/step-{step}.json")
        assert archive["questions_sha256"] == summary["questions_sha256"]
        examples = archive["examples"]
        assert len(examples) == config["n_prompts"]
        accuracy = sum(reward(example["completion"], example["answer"]) for example in examples) / len(examples)
        for row in rows:
            if row["step"] == step:
                assert row["policy_accuracy"] == accuracy and row["n_sequences"] == len(examples)
                assert 0 <= row["alpha"] <= 1 + 1e-6 and row["n_tokens"] > 0
    control = next(row for row in rows if row["step"] == 0 and row["variant"] == "bf16_no_lora")
    assert math.isclose(control["alpha"], 1, abs_tol=1e-6)
    write_json(DESTINATION / "teacher-forced-acceptance.json", summary)
    shutil.copyfile(directory / "acceptance.png", DESTINATION / "teacher-forced-acceptance.png")


def audit_selfspec_check(exit_code):
    directory = ROOT / "results/grpo-drift-selfspec"
    check_path = directory / "check.json"
    log = ROOT / ".cache/gpu-validation/grpo-drift-selfspec-check.log"
    config = read_json(ROOT / "config/selfspec_check_drift.json")
    errors = [line.strip() for line in log.read_text(errors="replace").splitlines()
              if re.search(r"(?:Error|Exception):", line)]
    payload = {"config": config, "exit_code": exit_code, "error_lines": errors[-12:],
               "stdout_sha256": file_hash(log), "greedy_mismatches": None}
    if check_path.is_file():
        check = read_json(check_path)
        assert check["config"] == dict(config, temperature=0.0, n_prompts=len(check["comparisons"]))
        mismatches = sum(row["baseline"] != row["specdec"] for row in check["comparisons"])
        assert mismatches == check["n_different"]
        assert (exit_code == 0) == (mismatches == 0)
        payload.update(status="matched" if not mismatches else "mismatch", greedy_mismatches=mismatches,
                       greedy_prompts=len(check["comparisons"]), report_sha256=file_hash(check_path))
    else:
        assert exit_code != 0
        payload["status"] = "blocked during generation"
    path = directory / "sampled.json"
    if path.is_file():
        assert payload["status"] == "matched"
        record = validate_archive(read_json(path), config)
        payload["sampled_metrics"] = record["stats"]
        rows = read_json(DESTINATION / "teacher-forced-acceptance.json")["records"]
        payload["teacher_forced_rtn4_expected_acceptance"] = {
            row["variant"]: row["alpha"] for row in rows if row["step"] == 400
            and row["variant"] in ("rtn4_live_lora", "rtn4_no_lora")
        }
    write_json(DESTINATION / "selfspec-compatibility.json", payload)
    print(payload["status"])


def audit_sampled_seeds():
    path = DESTINATION / "sampled-seeds.json"
    report = read_json(path)
    assert report["complete"] and [row["seed"] for row in report["rows"]] == [0, 1, 2]
    archives = {}
    shared_configs = {}
    for row in report["rows"]:
        seed = row["seed"]
        directory = ROOT / (f"results/grpo-drift-seeds/seed-{seed}" if seed else "results/batch_sweep")
        source = read_json(ROOT / row["source"])
        for mode, label in (("baseline", "baseline_bs1"), ("specdec", "specdec_g2_bs1")):
            case = directory / label
            archive = case / "outputs.json"
            config = read_json(case / "config.json")
            common = {key: value for key, value in config.items() if key not in ("seed", "results_path")}
            assert config["seed"] == seed and common == shared_configs.setdefault(mode, common)
            record = validate_archive(read_json(archive), config)
            stats = record["stats"]
            assert stats == source["runs"][label]["stats"]
            assert row[f"{mode}_tokens_per_sec"] == stats["tokens_per_sec"]
            assert row[f"{mode}_accuracy"] == stats["accuracy"]
            questions = [(item["question"], item["answer"]) for item in record["examples"]]
            assert fingerprint(questions) == source["questions_sha256"]
            relative = archive.relative_to(ROOT).as_posix()
            archives[relative] = file_hash(archive)
            if seed == 0:
                assert archives[relative] == source["source_archive_sha256"][relative]
            if mode == "specdec":
                assert row["acceptance_rate"] == stats["acceptance_rate"]
                assert row["mean_acceptance_length"] == stats["mean_acceptance_length"]
        assert math.isclose(row["speedup"], row["specdec_tokens_per_sec"] / row["baseline_tokens_per_sec"])
        row["question_hash"] = source["questions_sha256"]
    assert len({row["question_hash"] for row in report["rows"]}) == len(report["rows"])
    for key, aggregate in report["aggregate"].items():
        values = [row[key] for row in report["rows"]]
        assert aggregate == {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
    write_json(path, dict(report, archive_sha256=archives))
    print(f"Audited {len(archives)} matched seed archives")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("drift-3b", "cost", "cost-adapted", "filter", "pilot", "train",
                                         "drift-1.5b", "staleness", "staleness-seed", "acceptance", "selfspec-check",
                                         "sampled-seeds"))
    parser.add_argument("--rate", choices=("5e-5", "1e-4"), default="5e-5")
    parser.add_argument("--exit-code", type=int)
    args = parser.parse_args()
    if args.phase.startswith("drift-"):
        audit_drift(ROOT / "results" / args.phase.replace("drift-", "policy-drift-"), args.phase)
    elif args.phase == "pilot":
        audit_training(ROOT / f"results/grpo-drift-pilot-{args.rate}", f"pilot-{args.rate}")
    elif args.phase == "train":
        audit_training(ROOT / "results/grpo-drift-1.5b", "training")
    elif args.phase == "cost-adapted":
        audit_cost("grpo-drift-cost-adapted", "draft-cost-adapted")
    elif args.phase == "staleness-seed":
        audit_staleness("staleness-drift-seed1", "vllm-endpoints-seed1")
    elif args.phase == "selfspec-check":
        if args.exit_code is None:
            parser.error("selfspec-check needs the measured --exit-code")
        audit_selfspec_check(args.exit_code)
    else:
        {"cost": audit_cost, "filter": audit_filter, "staleness": audit_staleness,
         "acceptance": audit_acceptance, "sampled-seeds": audit_sampled_seeds}[args.phase]()


if __name__ == "__main__":
    main()
