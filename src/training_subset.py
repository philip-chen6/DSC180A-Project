"""Resolve archived GSM8K train row IDs to verified prompt/reward inputs."""

from src.data import _final_answer
from src.experiments import fingerprint, read_json


def load_mixed_train_subset(path):
    from datasets import load_dataset

    selection = read_json(path)
    if ((selection["dataset"], selection["dataset_config"], selection["split"])
            != ("openai/gsm8k", "main", "train") or not selection["complete"]):
        raise ValueError("Training requires a completed GSM8K train selection")
    sampled = selection["questions"]
    ids = [row["index"] for row in sampled]
    if len(ids) != len(set(ids)) or len(ids) != selection["retained"] or not ids:
        raise ValueError("Training selection has missing or duplicate row IDs")
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    examples = []
    for item in sampled:
        index = item["index"]
        if not 0 <= index < len(dataset):
            raise ValueError(f"GSM8K training row ID is out of range: {index}")
        if not 0 < item["correct"] < selection["config"]["num_generations"]:
            raise ValueError(f"GSM8K row {index} did not have mixed rewards")
        row = dataset[index]
        question = row["question"].strip()
        if fingerprint(question) != item["question_sha256"]:
            raise ValueError(f"GSM8K training question changed for row {index}")
        examples.append({"question": question, "answer": _final_answer(row["answer"], index)})
    return examples
