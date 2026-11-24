"""Reward adaptation and checkpoint/data contracts, without loading training models."""

import pytest

from src import train_grpo


def test_training_reward_uses_existing_numeric_scorer():
    assert train_grpo.gsm8k_reward(["#### 42.0", "#### 8"], ["42", "7"]) == [1.0, 0.0]
    assert train_grpo.gsm8k_reward([[{"role": "assistant", "content": "#### 7"}]], ["7"]) == [1.0]
    with pytest.raises(ValueError, match="counts"):
        train_grpo.gsm8k_reward(["#### 7"], [])


def test_checkpoint_steps_include_untrained_and_final():
    assert train_grpo.checkpoint_steps({"max_steps": 100, "save_steps": 25}) == [0, 25, 50, 75, 100]
    assert train_grpo.checkpoint_steps({"max_steps": 5, "save_steps": 5}) == [0, 5]


def test_training_uses_train_split_and_existing_prompt_formatter(monkeypatch):
    calls = []
    def load(split, n, seed):
        calls.append((split, n, seed))
        return [{"question": "Question", "answer": "42"}]
    monkeypatch.setattr(train_grpo, "load_gsm8k", load)
    monkeypatch.setattr(train_grpo, "format_prompt", lambda q, t: f"formatted:{q}")
    assert train_grpo.training_records({"n_train_prompts": 1, "seed": 0}, object()) == [
        {"prompt": "formatted:Question", "question": "Question", "answer": "42"}]
    assert calls == [("train", 1, 0)]


def test_nonfinite_metrics_are_explicitly_null():
    assert train_grpo._finite_logs({"reward": 0.5, "loss": float("nan")}) == {"reward": 0.5, "loss": None}


def test_training_refuses_to_overwrite_another_experiment(tmp_path):
    config = {"max_steps": 5, "save_steps": 5, "per_device_train_batch_size": 1,
              "gradient_accumulation_steps": 4, "num_generations": 4, "use_vllm": False,
              "output_dir": "checkpoints/prior", "results_dir": "results/new"}
    train_grpo.write_json(tmp_path / "checkpoints/prior/training-manifest.json", {"config": {"different": True}})
    with pytest.raises(RuntimeError, match="different settings"):
        train_grpo.run_training(config, tmp_path)
