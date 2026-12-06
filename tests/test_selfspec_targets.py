"""CPU tests for LoRA generation options and the acceptance/draftcost targets."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run
from src import generate


def test_draft_quantization_is_a_draft_setting():
    # Baseline configs are derived by removing these keys (check, draftcost).
    assert "draft_quantization" in generate.DRAFT_CONFIG_KEYS
    assert "lora_adapter" not in generate.DRAFT_CONFIG_KEYS


def test_generation_serves_lora_policy_and_quantized_draft(tmp_path, monkeypatch):
    adapter = tmp_path / "checkpoint-25"
    adapter.mkdir()
    llm = Mock()
    llm.generate.return_value = [SimpleNamespace(outputs=[SimpleNamespace(text="1", token_ids=[1])])]
    llm.get_metrics.return_value = []
    module = SimpleNamespace(__version__="test", LLM=Mock(return_value=llm), SamplingParams=Mock())
    request = Mock(return_value="lora-request")
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=request))
    config = {"target_model": "target", "draft_model": "target-awq", "num_speculative_tokens": 3,
              "draft_quantization": "awq_marlin", "temperature": 1.0, "max_tokens": 8, "seed": 0,
              "lora_adapter": str(adapter), "max_lora_rank": 32}

    generate.run_generation(["p"], config)
    args = module.LLM.call_args.kwargs
    assert args["enable_lora"] is True and args["max_lora_rank"] == 32
    assert args["speculative_config"] == {"model": "target-awq", "num_speculative_tokens": 3,
                                          "quantization": "awq_marlin"}
    request.assert_called_once_with("policy", 1, str(adapter))
    assert llm.generate.call_args.kwargs == {"use_tqdm": False, "lora_request": "lora-request"}

    with pytest.raises(RuntimeError, match="not found"):
        generate.run_generation(["p"], dict(config, lora_adapter=str(tmp_path / "missing")))


def test_acceptance_dispatches_with_default_config(tmp_path, monkeypatch):
    path = tmp_path / run.DEFAULT_CONFIGS["acceptance"]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"marker": "acceptance"}))
    monkeypatch.setattr(run, "ROOT", tmp_path)
    called = Mock()
    monkeypatch.setitem(sys.modules, "src.selfspec", SimpleNamespace(run_acceptance_study=called))
    assert run.main(["acceptance"]) == 0
    assert called.call_args.args[0] == {"marker": "acceptance"}
    assert called.call_args.kwargs == {"root": tmp_path}


def test_study_targets_reject_outputs():
    with pytest.raises(SystemExit):
        run.main(["acceptance", "--outputs", "x.json"])


def test_draftcost_times_each_model_and_writes_cost_ratios(tmp_path, monkeypatch):
    config = {
        "target": {"target_model": "target", "temperature": 1.0, "n_prompts": 2, "seed": 0},
        "lora_adapter": "checkpoints/grpo/checkpoint-200",
        "drafts": {"awq4_lora": {"model": "target-awq", "use_lora": True},
                   "small": {"model": "small", "quantization": "fp8"}},
        "results_path": "results/selfspec/draft_cost.json",
    }
    (tmp_path / "cost.json").write_text(json.dumps(config))
    monkeypatch.setattr(run, "ROOT", tmp_path)
    speeds = {"target": 100.0, "target-awq": 160.0, "small": 200.0}
    seen = []

    def fake_child(command, cwd, **kwargs):
        child = json.loads(open(command[command.index("--config") + 1]).read())
        seen.append(child)
        assert command[2] == "eval"
        stats = {"tokens_per_sec": speeds[child["target_model"]]}
        with open(command[command.index("--outputs") + 1], "w") as file:
            json.dump({"stats": stats}, file)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run.subprocess, "run", fake_child)
    assert run.main(["draftcost", "--config", "cost.json"]) == 0
    saved = json.loads((tmp_path / config["results_path"]).read_text())
    assert saved["cost_ratio"] == {"awq4_lora": pytest.approx(0.625), "small": 0.5}
    assert [child["target_model"] for child in seen] == ["target", "target-awq", "small"]
    assert seen[0]["lora_adapter"] == seen[1]["lora_adapter"] == config["lora_adapter"]
    assert "lora_adapter" not in seen[2] and seen[2]["quantization"] == "fp8"
    assert all("draft_model" not in child for child in seen)


def test_draftcost_rejects_draft_settings_in_target(tmp_path, monkeypatch):
    config = {"target": {"target_model": "t", "draft_model": "d"}, "drafts": {},
              "results_path": "r.json"}
    (tmp_path / "cost.json").write_text(json.dumps(config))
    monkeypatch.setattr(run, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="draft settings"):
        run.main(["draftcost", "--config", "cost.json"])


def test_drift_configs_are_consistent():
    root = run.ROOT / "config"
    acceptance = json.loads((root / "selfspec_acceptance_drift.json").read_text())
    from src.selfspec import validate_variant
    for variant in acceptance["variants"]:
        validate_variant(variant, acceptance["target_model"])
    train = json.loads((root / "train_grpo_drift.json").read_text())
    generation_batch = train["per_device_train_batch_size"] * train["gradient_accumulation_steps"]
    assert generation_batch % train["num_generations"] == 0
    cost = json.loads((root / "selfspec_cost_adapted.json").read_text())
    assert train["lora_r"] <= cost["target"]["max_lora_rank"]
