# Owner: Philip
"""CPU tests for generation wiring and measurement; these do not run vLLM."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import generate


# Provide deterministic outputs, timings, and the documented V1 metric shape.
@pytest.fixture
def fake_vllm(monkeypatch):
    config = {
        "target_model": "target",
        "temperature": 0.0,
        "max_tokens": 512,
        "n_prompts": 200,
        "seed": 0,
    }
    llm = Mock()
    llm.generate.side_effect = [
        [SimpleNamespace(outputs=[SimpleNamespace(text="42", token_ids=[1, 2, 3])])],
        [SimpleNamespace(outputs=[SimpleNamespace(text="7", token_ids=[4, 5])])],
    ]
    module = SimpleNamespace(__version__="test-version", LLM=Mock(return_value=llm),
                             SamplingParams=Mock())
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setattr(generate, "perf_counter", Mock(side_effect=[10.0, 12.0, 20.0, 23.0]))
    return config, module, llm


# Construct independent snapshots with duplicate engine labels.
def counters(drafts, proposed, accepted):
    return [SimpleNamespace(name=name, value=value / 2)
            for name, value in zip(generate.SPEC_COUNTERS, (drafts, proposed, accepted))
            for _ in range(2)]


# Verify real output-token counting and per-call timing, not elapsed/n latency.
def test_baseline_measurements(fake_vllm, capsys):
    config, module, llm = fake_vllm
    completions, stats = generate.run_generation(["one", "two"], config)
    assert completions == ["42", "7"]
    assert stats == {
        "config": "baseline", "n_prompts": 2, "tokens_per_sec": 1.0,
        "mean_latency_s": 2.5, "mean_output_len": 2.5,
        "mean_acceptance_length": None, "acceptance_rate": None, "accuracy": None,
        "batch_size": 1, "warmup_requests": 0, "wall_time_s": 5.0,
        "generated_tokens": 5, "latency_kind": "mean_single_request_wall_time",
        "mean_request_latency_s": None,
    }
    module.LLM.assert_called_once_with(model="target", seed=0, tensor_parallel_size=1,
                                       disable_log_stats=False)
    module.SamplingParams.assert_called_once_with(temperature=0.0, top_p=1.0, max_tokens=512, seed=0, n=1)
    assert [call.args[0] for call in llm.generate.call_args_list] == [["one"], ["two"]]
    assert all(call.kwargs == {"use_tqdm": False} for call in llm.generate.call_args_list)
    llm.get_metrics.assert_not_called()
    assert "vLLM version: test-version" in capsys.readouterr().out


# Use deltas, sum labels, and include one bonus token per verification step.
def test_speculative_metrics(fake_vllm, capsys):
    config, module, llm = fake_vllm
    config.update(draft_model="draft", num_speculative_tokens=5)
    llm.get_metrics.side_effect = [counters(100, 500, 300), counters(104, 520, 312)]
    _, stats = generate.run_generation(["one", "two"], config)
    assert module.LLM.call_args.kwargs["speculative_config"] == {
        "model": "draft", "num_speculative_tokens": 5,
    }
    assert stats["config"] == "specdec"
    assert stats["mean_acceptance_length"] == 4.0
    assert stats["acceptance_rate"] == pytest.approx(0.6)
    log = capsys.readouterr().out
    assert all(name in log for name in generate.SPEC_COUNTERS)


@pytest.mark.parametrize("speculative,label", [(False, "baseline_sample"), (True, "specdec_sample")])
def test_sampled_parameters_and_label(fake_vllm, speculative, label):
    config, module, llm = fake_vllm
    config.update(temperature=1.0, top_p=0.9)
    if speculative:
        config.update(draft_model="draft", num_speculative_tokens=5)
        llm.get_metrics.side_effect = [counters(0, 0, 0), counters(4, 20, 12)]
    _, stats = generate.run_generation(["one", "two"], config)
    module.SamplingParams.assert_called_once_with(temperature=1.0, top_p=0.9,
                                                  max_tokens=512, seed=0, n=1)
    assert stats["config"] == label
    assert stats["accuracy"] is None
    if speculative:
        assert stats["mean_acceptance_length"] == 4.0
        assert stats["acceptance_rate"] == pytest.approx(0.6)


def test_probabilistic_draft_is_forwarded_with_target_sampling(fake_vllm):
    config, module, llm = fake_vllm
    config.update(temperature=1.0, top_p=1.0, draft_model="draft",
                  num_speculative_tokens=5, draft_sample_method="probabilistic")
    llm.get_metrics.side_effect = [counters(0, 0, 0), counters(4, 20, 12)]
    _, stats = generate.run_generation(["one", "two"], config)
    assert module.LLM.call_args.kwargs["speculative_config"] == {
        "model": "draft", "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic",
    }
    assert module.SamplingParams.call_args.kwargs["temperature"] == 1.0
    assert stats["config"] == "specdec_sample"


# Distinguish unavailable metrics and unused speculation from measured rejection.
@pytest.mark.parametrize("case", ["missing_api", "unsupported_api", "missing_counter", "zero"])
def test_unavailable_acceptance_is_null(fake_vllm, case):
    config, _, llm = fake_vllm
    config.update(draft_model="draft", num_speculative_tokens=5)
    if case == "missing_api":
        del llm.get_metrics
    elif case == "unsupported_api":
        llm.get_metrics.side_effect = NotImplementedError
    elif case == "missing_counter":
        llm.get_metrics.return_value = counters(4, 20, 12)[:-2]
    else:
        llm.get_metrics.return_value = counters(0, 0, 0)
    _, stats = generate.run_generation(["one", "two"], config)
    assert stats["mean_acceptance_length"] is None
    assert stats["acceptance_rate"] is None


# A real zero acceptance rate must remain distinguishable from missing metrics.
def test_all_draft_tokens_rejected(fake_vllm):
    config, _, llm = fake_vllm
    config.update(draft_model="draft", num_speculative_tokens=5)
    llm.get_metrics.side_effect = [[], counters(4, 20, 0)]
    _, stats = generate.run_generation(["one", "two"], config)
    assert stats["mean_acceptance_length"] == 1.0
    assert stats["acceptance_rate"] == 0.0


# Reject invalid input before importing vLLM or allocating model memory.
def test_empty_prompts(fake_vllm):
    config, module, _ = fake_vllm
    with pytest.raises(ValueError, match="at least one prompt"):
        generate.run_generation([], config)
    module.LLM.assert_not_called()


def test_gpu_limits_forwarded(fake_vllm):
    config, module, _ = fake_vllm
    limits = {"gpu_memory_utilization": 0.7, "max_model_len": 2048, "max_num_seqs": 1}
    config.update(limits)
    generate.run_generation(["one", "two"], config)
    assert all(module.LLM.call_args.kwargs[key] == value for key, value in limits.items())


# Do not publish invalid acceptance rates if a metric resets during a run.
def test_counter_reset_fails(fake_vllm):
    config, _, llm = fake_vllm
    config.update(draft_model="draft", num_speculative_tokens=5)
    llm.get_metrics.side_effect = [counters(4, 20, 12), counters(1, 5, 3)]
    with pytest.raises(RuntimeError, match="counters reset"):
        generate.run_generation(["one", "two"], config)


def test_batch_submits_all_prompts_and_counts_tokens_once(fake_vllm, monkeypatch):
    config, module, llm = fake_vllm
    config.update(batch_size=4, max_num_seqs=1, label="baseline_bs4")
    first, second = [call[0] for call in llm.generate.side_effect]
    first.metrics = SimpleNamespace(arrival_time=10, finished_time=12)
    second.metrics = SimpleNamespace(arrival_time=10, finished_time=14)
    llm.generate.side_effect = [[first, second]]
    monkeypatch.setattr(generate, "perf_counter", Mock(side_effect=[10.0, 14.0]))
    completions, stats = generate.run_generation(["one", "two"], config)
    assert completions == ["42", "7"]
    assert module.LLM.call_args.kwargs["max_num_seqs"] == 4
    llm.generate.assert_called_once_with(["one", "two"], module.SamplingParams.return_value, use_tqdm=False)
    assert stats["tokens_per_sec"] == 1.25
    assert stats["wall_time_s"] == 4 and stats["generated_tokens"] == 5
    assert stats["mean_latency_s"] == 2 and stats["mean_request_latency_s"] == 3
    assert stats["latency_kind"] == "amortized_batch_wall_time_per_prompt"
    assert stats["config"] == "baseline_bs4"


def test_warmup_excluded_from_timing_and_acceptance(fake_vllm, monkeypatch):
    config, _, llm = fake_vllm
    config.update(batch_size=2, warmup_requests=2, draft_model="draft", num_speculative_tokens=2)
    measured = [call[0] for call in llm.generate.side_effect]
    llm.generate.side_effect = [[], measured]
    llm.get_metrics.side_effect = [counters(100, 200, 150), counters(104, 208, 156)]
    monkeypatch.setattr(generate, "perf_counter", Mock(side_effect=[10.0, 14.0]))
    _, stats = generate.run_generation(["one", "two"], config)
    assert stats["generated_tokens"] == 5 and stats["tokens_per_sec"] == 1.25
    assert stats["mean_acceptance_length"] == 2.5 and stats["acceptance_rate"] == 0.75
    assert [call[0] for call in llm.method_calls] == [
        "generate", "reset_prefix_cache", "get_metrics", "generate", "get_metrics"]


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_batch_size_rejected_before_engine(fake_vllm, value):
    config, module, _ = fake_vllm
    with pytest.raises(ValueError, match="batch_size"):
        generate.run_generation(["one"], dict(config, batch_size=value))
    module.LLM.assert_not_called()
