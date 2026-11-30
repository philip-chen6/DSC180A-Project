"""Measure full-vocabulary policy drift and LoRA update norms on GSM8K."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import format_prompt, load_gsm8k
from src.experiments import fingerprint, read_json, record_provenance, write_json
from src.selfspec import discover_checkpoints, sample_rollouts
from src.staleness import file_hash


def divergences(policy_logits, reference_logits, temperature):
    import torch

    p_log = (policy_logits.float() / temperature).log_softmax(-1)
    q_log = (reference_logits.float() / temperature).log_softmax(-1)
    p, q = p_log.exp(), q_log.exp()
    kl = (p * (p_log - q_log)).sum(-1)
    tv = (p - q).abs().sum(-1) * 0.5
    return kl, tv


def adapter_norms(policy):
    import torch

    rows = []
    for name, module in policy.named_modules():
        if not hasattr(module, "lora_A") or "default" not in module.lora_A:
            continue
        # ||BA||²_F = <BᵀB, AAᵀ>, avoiding materializing a dense delta.
        a = module.lora_A["default"].weight.double()
        b = module.lora_B["default"].weight.double()
        unscaled = ((b.T @ b) * (a @ a.T)).sum().clamp_min(0).sqrt().item()
        scale = module.scaling["default"]
        weight = module.get_base_layer().weight
        base_norm = torch.linalg.vector_norm(weight, dtype=torch.float32).item()
        rows.append({"module": name, "ba_frobenius": unscaled, "scale": scale,
                     "delta_frobenius": unscaled * abs(scale), "base_frobenius": base_norm})
    if not rows:
        raise RuntimeError("No LoRA layers found in the policy")
    base = sum(row["base_frobenius"] for row in rows)
    delta = sum(row["delta_frobenius"] for row in rows)
    return {"sum_ba_frobenius": sum(row["ba_frobenius"] for row in rows),
            "sum_scaled_delta_frobenius": delta, "sum_base_frobenius": base,
            "scaled_delta_relative_to_base": delta / base, "layers": rows}


def plot_drift(rows, output, acceptance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = [("mean_kl", "KL(policy || step 0), nats"), ("mean_tv", "Total variation"),
               ("relative_lora_update", "Scaled LoRA norm / base norm")]
    if acceptance:
        columns.append(("draft_acceptance", "Fixed draft acceptance (%)"))
    fig, axes = plt.subplots(1, len(columns), figsize=(4.15 * len(columns), 3.7))
    for ax, (key, title) in zip(axes, columns, strict=True):
        selected = [row for row in rows if key in row]
        ax.plot([r["step"] for r in selected], [r[key] for r in selected], marker="o")
        ax.set(xlabel="Optimizer step", ylabel=title, xticks=[r["step"] for r in rows])
        ax.grid(alpha=0.23)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run(config):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = ROOT / config["output_dir"]
    provenance = record_provenance(ROOT, directory, config, (
        "scripts/measure-policy-drift.py", "src/data.py", "src/selfspec.py"))
    checkpoints = discover_checkpoints(str(ROOT / config["adapter_dir"]), config["steps"])
    examples = load_gsm8k("test", config["n_prompts"], config["seed"])
    revision = config["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=revision)
    prompts = [format_prompt(example["question"], tokenizer) for example in examples]
    question_hash = fingerprint(examples)
    acceptance = {}
    if config.get("acceptance_source"):
        acceptance = {row["step"]: 100 * row["acceptance_rate"]
                      for row in read_json(ROOT / config["acceptance_source"])["rows"]}
    base = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    rows = []
    summary = {"provenance": provenance, "questions_sha256": question_hash,
               "mean_definition": "Token-weighted means on policy-sampled held-out rollouts, including generated EOS.",
               "acceptance_note": "End-to-end acceptance uses its separately recorded held-out question set.",
               "rows": rows, "complete": False}
    for step, adapter in checkpoints:
        path = directory / f"step-{step}.json"
        adapter_hash = file_hash(Path(adapter) / "adapter_model.safetensors") if adapter else None
        if path.exists():
            result = read_json(path)
            if result["questions_sha256"] != question_hash or result["adapter_sha256"] != adapter_hash:
                raise RuntimeError(f"Inputs changed for step {step}")
            row = result["stats"]
        else:
            started = time.perf_counter()
            print(f"Policy drift: step {step}", flush=True)
            policy = PeftModel.from_pretrained(base, adapter).eval() if adapter else base
            sequences = sample_rollouts(policy, tokenizer, prompts, config["temperature"],
                                        config["max_tokens"], config["seed"], config["batch_size"])
            totals = {"kl": 0.0, "tv": 0.0, "tokens": 0}
            per_sequence = []
            with torch.inference_mode():
                for prompt, completion in sequences:
                    ids = torch.tensor([prompt + completion[:-1]], device="cuda")
                    if adapter:
                        p = policy(input_ids=ids, use_cache=False, logits_to_keep=len(completion)).logits[0]
                        with policy.disable_adapter():
                            q = policy(input_ids=ids, use_cache=False, logits_to_keep=len(completion)).logits[0]
                        kl_sum, tv_sum = 0.0, 0.0
                        for start in range(0, len(completion), 64):
                            kl, tv = divergences(p[start:start + 64], q[start:start + 64], config["temperature"])
                            kl_sum += kl.sum().item()
                            tv_sum += tv.sum().item()
                        del p, q
                    else:
                        # The two policies are identical by construction at step zero.
                        kl_sum = tv_sum = 0.0
                    totals["kl"] += kl_sum
                    totals["tv"] += tv_sum
                    totals["tokens"] += len(completion)
                    per_sequence.append({"completion_tokens": len(completion), "kl_sum": kl_sum, "tv_sum": tv_sum})
                norms = adapter_norms(policy) if adapter else None
            if adapter:
                base = policy.unload().eval()
                del policy
            row = {"step": step, "n_sequences": len(sequences), "n_tokens": totals["tokens"],
                   "mean_kl": totals["kl"] / totals["tokens"], "mean_tv": totals["tv"] / totals["tokens"],
                   "relative_lora_update": norms["scaled_delta_relative_to_base"] if norms else 0.0,
                   "sum_ba_frobenius": norms["sum_ba_frobenius"] if norms else 0.0,
                   "sum_scaled_delta_frobenius": norms["sum_scaled_delta_frobenius"] if norms else 0.0,
                   "wall_time_s": time.perf_counter() - started}
            write_json(path, {"questions_sha256": question_hash, "adapter_sha256": adapter_hash,
                              "stats": row, "norms": norms, "per_sequence": per_sequence,
                              "completion_token_ids": [completion for _, completion in sequences]})
        rows.append(dict(row, draft_acceptance=acceptance[step]) if step in acceptance else row)
        write_json(directory / "summary.json", summary)
        plot_drift(rows, directory / "drift.png", acceptance)
        print(row, flush=True)
    records = [json.loads(line) for line in
               (ROOT / config["trainer_log"]).read_text(encoding="utf-8").splitlines()]
    summary["training_rewards"] = [
        {key: entry[key] for key in ("step", "reward", "reward_std", "frac_reward_zero_std", "kl")
         if key in entry} for entry in records if "reward" in entry
    ]
    summary["complete"] = True
    write_json(directory / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(read_json(parser.parse_args().config))
