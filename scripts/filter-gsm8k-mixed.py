"""Find train-split questions that give GRPO a mixed correctness signal."""

import argparse
from collections import Counter
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import format_prompt, load_gsm8k
from src.experiments import fingerprint, read_json, record_provenance, write_json
from src.reward import reward


def run(config):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    directory = ROOT / config["archive_dir"]
    provenance = record_provenance(ROOT, directory, config, (
        "scripts/filter-gsm8k-mixed.py", "src/data.py", "src/reward.py"))
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    indices = sorted(random.Random(config["seed"]).sample(range(len(dataset)), config["n_candidates"]))
    examples = load_gsm8k("train", config["n_candidates"], config["seed"])
    for index, example in zip(indices, examples, strict=True):
        if dataset[index]["question"].strip() != example["question"]:
            raise RuntimeError("Candidate IDs differ from the shared GSM8K loader")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["model_revision"])
    prompts = [format_prompt(example["question"], tokenizer) for example in examples]
    engine = LLM(model=config["model"], revision=config["model_revision"],
                 gpu_memory_utilization=config["gpu_memory_utilization"], max_num_seqs=config["concurrency"],
                 max_model_len=config["max_model_len"], max_num_batched_tokens=config["max_model_len"],
                 seed=config["seed"], dtype="bfloat16")
    records, total_seconds, total_tokens = [], 0.0, 0
    n = config["num_generations"]
    for start in range(0, len(examples), config["chunk_questions"]):
        end = min(start + config["chunk_questions"], len(examples))
        archive = directory / f"chunk-{start:04d}.json"
        identities = indices[start:end]
        expected = fingerprint(list(zip(identities, examples[start:end], strict=True)))
        if archive.exists():
            chunk = read_json(archive)
            if chunk["inputs_sha256"] != expected:
                raise RuntimeError(f"GSM8K candidate inputs changed in {archive}")
        else:
            params = [SamplingParams(n=n, temperature=config["temperature"], top_p=1.0,
                                     max_tokens=config["max_tokens"], seed=config["seed"] + i)
                      for i in identities]
            t0 = time.perf_counter()
            outputs = engine.generate(prompts[start:end], params, use_tqdm=False)
            elapsed = time.perf_counter() - t0
            results = []
            for index, example, output in zip(identities, examples[start:end], outputs, strict=True):
                if len(output.outputs) != n:
                    raise RuntimeError(f"Expected {n} completions for train question {index}")
                completions = [{"text": item.text, "tokens": len(item.token_ids),
                                "reward": reward(item.text, example["answer"])} for item in output.outputs]
                results.append({"index": index, **example, "completions": completions})
            chunk = {"inputs_sha256": expected, "wall_time_s": elapsed, "records": results}
            write_json(archive, chunk)
        records.extend(chunk["records"])
        total_seconds += chunk["wall_time_s"]
        counts = Counter()
        total_tokens = 0
        kept = []
        for row in records:
            scores = row["completions"]
            correct = int(sum(item["reward"] for item in scores))
            counts[correct] += 1
            total_tokens += sum(item["tokens"] for item in scores)
            if 0 < correct < n:
                kept.append({"index": row["index"], "correct": correct,
                             "question_sha256": fingerprint(row["question"])})
        summary = {"dataset": "openai/gsm8k", "dataset_config": "main", "split": "train",
                   "config": config, "provenance": provenance, "processed": len(records),
                   "retained": len(kept), "reward_histogram": dict(sorted(counts.items())),
                   "generation_wall_time_s": total_seconds, "generated_tokens": total_tokens,
                   "complete": len(records) == len(examples), "questions": kept}
        write_json(directory / "summary.json", summary)
        print(f"Filter: {len(records)}/{len(examples)} scored, {len(kept)} retained", flush=True)
    write_json(ROOT / config["output_file"], summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(read_json(parser.parse_args().config))
