"""LoRA GRPO training; speculative decoding is used only in later evaluation."""

import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

from src.data import format_prompt, load_gsm8k
from src.experiments import fingerprint, read_json, record_provenance, write_json
from src.reward import reward


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and all(isinstance(message, dict) for message in completion):
        return "".join(message["content"] for message in completion if message.get("role") == "assistant")
    raise TypeError("Expected text or assistant messages from GRPO generation")


def gsm8k_reward(completions, answer, **kwargs):
    """Adapt TRL's batch API to the teammate-owned scalar correctness reward."""
    if len(completions) != len(answer):
        raise ValueError("Completion and gold-answer counts differ")
    return [reward(completion_text(completion), gold)
            for completion, gold in zip(completions, answer, strict=True)]


def checkpoint_steps(config):
    maximum, interval = config["max_steps"], config["save_steps"]
    if maximum < 1 or interval < 1:
        raise ValueError("max_steps and save_steps must be positive")
    return sorted({0, maximum, *range(interval, maximum + 1, interval)})


def training_records(config, tokenizer):
    if config.get("training_subset"):
        from src.training_subset import load_mixed_train_subset

        subset = Path(__file__).resolve().parents[1] / config["training_subset"]
        examples = load_mixed_train_subset(subset)
    else:
        examples = load_gsm8k("train", config["n_train_prompts"], config["seed"])
    return [{"prompt": format_prompt(e["question"], tokenizer), "answer": e["answer"],
             "question": e["question"]} for e in examples]


def _finite_logs(logs):
    clean = {}
    for name, value in logs.items():
        if isinstance(value, (int, float)):
            clean[name] = value if math.isfinite(value) else None
        elif isinstance(value, (str, bool)) or value is None:
            clean[name] = value
        elif hasattr(value, "item"):
            number = value.item()
            clean[name] = number if math.isfinite(number) else None
    return clean


def plot_training(progress, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    points = [entry for entry in progress if isinstance(entry.get("reward"), (int, float))]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot([p["step"] for p in points], [p["reward"] for p in points], alpha=0.35, label="Per-step rollout reward")
    window = 10
    if points:
        means = [statistics.mean(p["reward"] for p in points[max(0, i - window + 1):i + 1])
                 for i in range(len(points))]
        ax.plot([p["step"] for p in points], means, label="10-step moving mean")
    ax.set(xlabel="Optimizer step", ylabel="Mean numeric correctness reward", ylim=(-0.03, 1.03),
           title="GSM8K GRPO training reward (sampled rollouts)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_training(config, root):
    """Train one configured policy; keep smoke/full directories independent."""
    root = Path(root)
    output, results = root / config["output_dir"], root / config["results_dir"]
    wanted = checkpoint_steps(config)
    if config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] % config["num_generations"]:
        raise ValueError("Effective batch size must be divisible by num_generations")
    if config["use_vllm"] and config.get("speculative_config"):
        raise ValueError("Speculative decoding must not be used inside training")
    prior_manifest = output / "training-manifest.json"
    if prior_manifest.exists() and read_json(prior_manifest)["config"] != config:
        raise RuntimeError("Training output_dir already belongs to different settings; choose a fresh directory")
    sources = ("run.py", "src/train_grpo.py", "src/data.py", "src/reward.py", "src/experiments.py",
               "requirements.txt", "requirements-gpu-lock.txt")
    if config.get("training_subset"):
        sources += ("src/training_subset.py", config["training_subset"])
    record_provenance(root, results, config, sources)
    if (results / "summary.json").exists():
        saved = read_json(results / "summary.json")
        if saved.get("completed_steps") == config["max_steps"]:
            print(f"Training already completed: {results}", flush=True)
            return 0

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["model_revision"], padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = training_records(config, tokenizer)
    prompt_lengths = [len(tokenizer.encode(row["prompt"], add_special_tokens=False)) for row in rows]
    dataset = Dataset.from_list(rows)
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config["model_revision"], dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=config["lora_r"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
        target_modules=config["lora_target_modules"], bias="none", task_type="CAUSAL_LM",
    ))
    model.to("cuda")
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise RuntimeError("Expected only LoRA parameters to be trainable")
    settings = dict(
        output_dir=str(output), max_steps=config["max_steps"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        num_generations=config["num_generations"], max_completion_length=config["max_completion_length"],
        temperature=config["temperature"], top_p=config["top_p"], top_k=0,
        learning_rate=config["learning_rate"], beta=config["beta"], loss_type=config["loss_type"],
        optim=config["optimizer"], lr_scheduler_type=config["lr_scheduler_type"],
        warmup_steps=math.ceil(config["warmup_ratio"] * config["max_steps"]),
        weight_decay=config["weight_decay"], max_grad_norm=config["max_grad_norm"], bf16=True, tf32=config["tf32"],
        gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": config["checkpoint_use_reentrant"]},
        use_vllm=config["use_vllm"], vllm_mode="colocate", vllm_enable_sleep_mode=True,
        vllm_gpu_memory_utilization=config["vllm_gpu_memory_utilization"],
        vllm_max_model_length=config["max_model_len"],
        generation_kwargs={"use_cache": True}, cache_implementation=config["cache_implementation"],
        logging_steps=config["logging_steps"], logging_nan_inf_filter=False, save_strategy="steps", save_steps=config["save_steps"],
        save_only_model=config["save_only_model"], report_to=[], push_to_hub=False,
        seed=config["seed"], data_seed=config["seed"], remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    args = GRPOConfig(**settings)
    write_json(results / "effective-training-args.json", args.to_dict())
    manifest = {"config": config, "model": config["model"], "model_revision": config["model_revision"],
                "trainable_parameters": sum(p.numel() for _, p in trainable),
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "quantization": None, "generation_backend": "vllm_colocate" if config["use_vllm"] else "transformers",
                "training_questions_sha256": fingerprint([(r["question"], r["answer"]) for r in rows]),
                "max_prompt_tokens": max(prompt_lengths), "checkpoint_steps": wanted}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training-manifest.json", manifest)
    write_json(results / "training-manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    progress_path, times_path = results / "metrics.jsonl", results / "step-times.json"
    history = [json.loads(line) for line in progress_path.read_text().splitlines()] if progress_path.exists() else []
    times = read_json(times_path) if times_path.exists() else []
    trainer = None

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if state.global_step == 0 and not (output / "checkpoint-0/adapter_config.json").exists():
                trainer.save_model(str(output / "checkpoint-0"))
                write_json(output / "checkpoint-0/step.json", {"step": 0, "untrained": True})

        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            times.append({"step": state.global_step, "wall_time_s": time.perf_counter() - self.started})
            write_json(times_path, times)
            if state.global_step == config["max_steps"]:
                control.should_save = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            entry = dict(_finite_logs(logs or {}), step=state.global_step)
            history.append(entry)
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
            write_json(results / "progress.json", {"step": state.global_step, "metrics": history})
            if any(name in entry and entry[name] is None for name in ("loss", "grad_norm")):
                raise RuntimeError("Non-finite GRPO loss or gradient; training stopped")

        def on_save(self, args, state, control, **kwargs):
            write_json(output / f"checkpoint-{state.global_step}/step.json", {"step": state.global_step})

    trainer = GRPOTrainer(model=model, reward_funcs=gsm8k_reward, args=args,
                          train_dataset=dataset, processing_class=tokenizer, callbacks=[Progress()])
    existing = sorted((p for p in output.glob("checkpoint-*") if (p / "trainer_state.json").exists()),
                      key=lambda p: int(p.name.split("-")[-1]))
    start = time.perf_counter()
    trainer.train(resume_from_checkpoint=str(existing[-1]) if existing else None)
    torch.cuda.synchronize()
    runtime = time.perf_counter() - start
    completed = trainer.state.global_step
    if completed != config["max_steps"]:
        raise RuntimeError(f"Training stopped at {completed}, expected {config['max_steps']}")
    for step in wanted:
        if not (output / f"checkpoint-{step}/adapter_config.json").exists():
            raise RuntimeError(f"Missing requested adapter checkpoint {step}")
    if not any("reward" in entry for entry in history):
        raise RuntimeError("Trainer did not emit per-step reward metrics")
    steady = [entry["wall_time_s"] for entry in times if entry["step"] > 1] or [entry["wall_time_s"] for entry in times]
    summary = dict(manifest, completed_steps=completed, train_wall_time_s=runtime,
                   median_step_s=statistics.median(steady), estimated_100_step_s=statistics.median(steady) * 100,
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    adapter_hashes = {}
    for step in (0, completed):
        with (output / f"checkpoint-{step}/adapter_model.safetensors").open("rb") as stream:
            adapter_hashes[str(step)] = hashlib.file_digest(stream, "sha256").hexdigest()
    summary["adapter_sha256"] = adapter_hashes
    summary["steps_with_nonzero_gradient"] = sum(
        bool(entry.get("grad_norm") and entry["grad_norm"] > 0) for entry in history)
    write_json(results / "summary.json", summary)
    plot_training(history, results / "reward.png")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _completion_text(completion: Any) -> str:
    """Return text for a plain-string or conversational TRL completion."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    raise TypeError(f"unsupported completion type {type(completion).__name__}.")


def gsm8k_correctness(completions: list[Any], answer: list[str], **_: Any) -> list[float]:
    """TRL reward function: 1.0 for a numerically correct final answer, else 0.0.

    TRL passes dataset columns as keyword arguments, so ``answer`` holds the
    gold final answers aligned with ``completions``.
    """
    if len(completions) != len(answer):
        raise ValueError("completions and answers must align.")
    return [reward(_completion_text(c), gold) for c, gold in zip(completions, answer)]


def build_dataset(examples: list[dict], tokenizer: Any) -> Any:
    """Build a TRL prompt dataset with the same chat prompts as evaluation."""
    from datasets import Dataset

    return Dataset.from_list([
        {"prompt": format_prompt(example["question"], tokenizer), "answer": example["answer"]}
        for example in examples
    ])


def train_grpo(config: dict) -> str:
    """Train a LoRA policy with GRPO and return the output directory.

    Config keys: ``target_model``, ``n_train``, ``seed``, ``output_dir``,
    ``lora`` (peft ``LoraConfig`` kwargs), and ``grpo`` (TRL ``GRPOConfig``
    kwargs such as learning_rate, num_generations, max_completion_length,
    temperature, max_steps, save_steps). Set ``grpo.save_steps`` to the
    checkpoint spacing you want to study; each checkpoint stores the adapter.
    """
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(config["target_model"])
    examples = load_gsm8k("train", config["n_train"], config["seed"])
    dataset = build_dataset(examples, tokenizer)
    args = GRPOConfig(output_dir=config["output_dir"], seed=config["seed"], **config["grpo"])
    trainer = GRPOTrainer(
        model=config["target_model"],
        reward_funcs=[gsm8k_correctness],
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(**config["lora"]),
    )
    trainer.train()
    trainer.save_model(f"{config['output_dir']}/final")
    print(f"GRPO adapters saved under {config['output_dir']}", flush=True)
    return config["output_dir"]
