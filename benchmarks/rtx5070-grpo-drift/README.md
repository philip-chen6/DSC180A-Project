# Policy drift and fixed-draft acceptance

All runs used the RTX 5070 WSL2 environment from the [setup guide](../../README.md):
Ubuntu 24.04.5, Python 3.12.3, NVIDIA driver 621.01, PyTorch 2.13.0, vLLM 0.32.0,
Transformers 5.19.0, TRL 1.17.1, PEFT 0.21.2 ([captured environment](environment.json)).
Each section gives the command that produced the result and the audit that
recomputes the committed JSON from the raw (local, git-ignored) outputs.

The source hashes recorded in these JSON files match commit `bd412bd`; check
it out to re-run an audit against the exact code that produced the numbers.

## 3B checkpoint drift

KL and total variation (TV) compare each LoRA checkpoint of the
[3B GRPO run](../rtx5070-grpo/README.md) with its base, over the full vocabulary,
on sampled completions of the same held-out questions. The norm column is the
summed Frobenius norm of the scaled LoRA updates over that of the base
matrices. Acceptance comes from the earlier vLLM checkpoint benchmark.

| Step | Tokens scored | KL (nats) | TV | Relative scaled update | Fixed-draft acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,075 | 0 | 0% | 0% | 80.51% |
| 25 | 10,650 | 0.002786 | 1.110% | 0.02950% | 80.08% |
| 50 | 9,969 | 0.003801 | 1.329% | 0.03714% | 80.71% |
| 75 | 10,221 | 0.003433 | 1.223% | 0.03890% | 81.62% |
| 100 | 10,534 | 0.003596 | 1.239% | 0.03944% | 81.20% |

The short run moved the policy only slightly, so it is a weak test of staleness.

![3B policy drift alongside fixed-draft acceptance](drift-3b.png)

```bash
python scripts/measure-policy-drift.py --config config/policy_drift_3b.json
python scripts/audit-drift-study.py drift-3b
```

Audit: [drift-3b.json](drift-3b.json)

## Standalone draft cost

The same 20 held-out questions, timed serially at temperature 1, each model in
its own process. The cost ratio is target tokens/s over draft tokens/s. These
timings include prefill, so they are only proxies for draft cost inside a
speculative engine.

| Model | Runtime dtype | Kernel | Tokens/s, no LoRA | Cost ratio, no LoRA | Cost ratio, step-400 LoRA |
| --- | --- | --- | ---: | ---: | ---: |
| 1.5B BF16 target | BF16 | Dense | 156.75 | — | — |
| 1.5B AWQ | FP16 | Marlin | 304.06 | 0.5155 | 0.5876 |
| 1.5B GPTQ-Int4 | FP16 | Marlin | 296.68 | 0.5283 | 0.5838 |
| Fixed 0.5B draft (never adapted) | BF16 | Dense | 377.19 | 0.4156 | 0.3716 |

```bash
python run.py draftcost --config config/selfspec_cost_base.json
python scripts/audit-drift-study.py cost
python run.py draftcost --config config/selfspec_cost_adapted.json
python scripts/audit-drift-study.py cost-adapted
```

Audits: [draft-cost.json](draft-cost.json), [draft-cost-adapted.json](draft-cost-adapted.json)

## GSM8K difficulty screening

The 1.5B base sampled eight answers for each of 1,600 GSM8K training
questions. We kept the questions with mixed correctness, since all-right or
all-wrong groups give GRPO no signal. None of the kept questions exactly
matches a test question.

| Candidates | Answers scored | Mixed groups kept | All wrong | All correct |
| ---: | ---: | ---: | ---: | ---: |
| 1,600 | 12,800 | 1,152 (72.0%) | 99 | 349 |

The kept row IDs, with question fingerprints, are in
[`data/gsm8k_train_mixed.json`](../../data/gsm8k_train_mixed.json).

```bash
python scripts/filter-gsm8k-mixed.py --config config/filter_gsm8k_mixed.json
python scripts/audit-drift-study.py filter
```

Audit: [filter-summary.json](filter-summary.json)

## 1.5B GRPO learning-rate pilots

Two 30-step pilots of the full recipe. Rollouts come from Transformers, not
vLLM, which avoids TRL's in-place LoRA merge rounding the frozen BF16 weights.

| Learning rate | First 10 / last 10 mean reward | Identical-reward groups | Final-window rollout KL | Wall time |
| ---: | ---: | ---: | ---: | ---: |
| 5e-5 | 0.6813 / 0.6406 | 30.0% | 0.01096 | 941.57 s |
| 1e-4 | 0.6813 / 0.6688 | 25.8% | 0.02428 | 973.23 s |

Since the goal was to move the policy, the full run uses 1e-4.

```bash
python scripts/make-grpo-pilot.py 1e-4     # writes a 30-step config under .cache/
python run.py train_grpo --config .cache/gpu-validation/grpo-drift-pilot-1e-4.json
python scripts/audit-drift-study.py pilot --rate 1e-4
```

Audits: [pilot-5e-5.json](pilot-5e-5.json) ([figure](pilot-5e-5-reward-and-signal.png)),
[pilot-1e-4.json](pilot-1e-4.json) ([figure](pilot-1e-4-reward-and-signal.png))

## Full 400-step training

[`config/train_grpo_drift.json`](../../config/train_grpo_drift.json), run to
step 400 with all nine checkpoints. Training was paused and resumed three
times (from checkpoints 100, 150 and 350) with
`scripts/prepare-grpo-resume.py`, which also works around a Transformers
loader issue with the frozen `ref/` adapter. The audit verifies the complete
step sequence and that every frozen reference adapter equals the initial one.

| Metric | Value |
| --- | ---: |
| Sum of step times | 3 h 18 min 9 s |
| Median optimizer step | 29.05 s |
| First 10 / last 10 rollout mean reward | 0.6781 / 0.8031 |
| Groups with identical rewards | 39.5% |
| Mean logged rollout KL | 0.02114 |
| Completions reaching the length cap | 0.77% |

```bash
python run.py train_grpo --config config/train_grpo_drift.json
# after a stop: python scripts/prepare-grpo-resume.py --config config/train_grpo_drift.json --step <N> --archive <new-dir>
```

Audit: [training.json](training.json) · [reward and mixed-group signal](training-reward-and-signal.png)

## Teacher-forced draft acceptance

At each of the nine checkpoints the target sampled one completion for each of
50 held-out questions, and every draft variant scored those same prefixes.
Expected acceptance is the token-weighted mean of `sum(min(p, q))`. RTN weights
are quantized then dequantized. Predicted speedup uses the cost ratios above.

| Draft variant | Step 0 | Step 400 | Predicted speedup at step 400, 2 draft tokens |
| --- | ---: | ---: | ---: |
| RTN4, live LoRA | 86.83% | 91.23% | 1.351× |
| RTN4, no adapter | 86.83% | 89.80% | 1.332× |
| RTN4, refresh every 100 steps | 86.83% | 91.23% | 1.351× |
| RTN8, live LoRA | 98.56% | 99.13% | — |
| NF4, live LoRA | 89.50% | 93.30% | — |
| Fixed Qwen2.5-0.5B | 75.84% | 83.23% | 1.379× |
| Same BF16 base, no adapter | 100.00% | 96.21% | — |

The BF16-base control isolates policy drift (−3.79 points by step 400).

![Teacher-forced acceptance across checkpoints](teacher-forced-acceptance.png)

```bash
python run.py acceptance --config config/selfspec_acceptance_drift.json
python scripts/audit-drift-study.py acceptance
```

Audit: [teacher-forced-acceptance.json](teacher-forced-acceptance.json)

## Exact 1.5B policy drift

Same method as the 3B section, on separately sampled prefixes.

| Step | Tokens scored | KL (nats) | TV | Relative scaled LoRA norm |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 11,600 | 0.000000 | 0.000% | 0.0000% |
| 50 | 13,250 | 0.026566 | 4.457% | 0.1735% |
| 100 | 12,696 | 0.018995 | 4.099% | 0.2559% |
| 150 | 14,461 | 0.027676 | 5.072% | 0.3054% |
| 200 | 11,514 | 0.018343 | 4.073% | 0.3323% |
| 250 | 11,549 | 0.015788 | 3.831% | 0.3480% |
| 300 | 12,141 | 0.020198 | 4.182% | 0.3569% |
| 350 | 12,488 | 0.017029 | 4.006% | 0.3590% |
| 400 | 12,016 | 0.015870 | 3.908% | 0.3592% |

The LoRA norm kept growing while KL and TV leveled off after step 50.

![Token-distribution and adapter-norm drift](drift-1.5b.png)

```bash
python scripts/measure-policy-drift.py --config config/policy_drift_1.5b.json
python scripts/audit-drift-study.py drift-1.5b
```

Audit: [drift-1.5b.json](drift-1.5b.json)

## vLLM checkpoint benchmarks

Each merged checkpoint, 100 held-out questions, fixed 0.5B draft with two
probabilistic tokens, temperature 1, concurrency 1, warmed, 0.55 memory budget.

| Step | Baseline tok/s | Speculative tok/s | Speedup | Acceptance | Accuracy, baseline / spec. |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 163.10 | 143.60 | 0.880× | 78.95% | 57% / 50% |
| 50 | 164.26 | 157.87 | 0.961× | 83.57% | 71% / 68% |
| 100 | 163.57 | 164.37 | 1.005× | 81.97% | 73% / 67% |
| 150 | 164.17 | 152.16 | 0.927× | 81.74% | 73% / 73% |
| 200 | 164.06 | 153.55 | 0.936× | 80.74% | 76% / 72% |
| 250 | 164.26 | 155.94 | 0.949× | 81.79% | 75% / 74% |
| 300 | 164.61 | 149.20 | 0.906× | 82.26% | 77% / 78% |
| 350 | 164.03 | 151.16 | 0.922× | 82.38% | 69% / 71% |
| 400 | 163.56 | 154.42 | 0.944× | 81.98% | 73% / 75% |

The cost model predicted 1.379× at step 400; vLLM measured 0.944×. The model
leaves out verification and engine overhead.

![Checkpoint acceptance, throughput, and accuracy](vllm-checkpoints.png)

A second seed (another 100 questions) repeated the endpoints: 0.929× at 78.84%
acceptance at step 0, 0.943× at 82.50% at step 400
([audit](vllm-endpoints-seed1.json), [figure](vllm-endpoints-seed1.png)).

```bash
python run.py staleness --config config/staleness_drift.json
python scripts/audit-drift-study.py staleness
python run.py staleness --config config/staleness_drift_endpoints_seed1.json
python scripts/audit-drift-study.py staleness-seed
```

Audit: [vllm-checkpoints.json](vllm-checkpoints.json)

## Live LoRA with an AWQ draft (failed)

The greedy check with the step-400 adapter on the target and an AWQ draft
failed at engine startup: the AWQ kernel expected FP16 activations and got
BF16. Greedy agreement, draft adapter routing, and sampled AWQ throughput are
therefore untested.

```bash
python run.py check --config config/selfspec_check_drift.json --outputs results/grpo-drift-selfspec/check.json
python scripts/audit-drift-study.py selfspec-check --exit-code 1
```

Audit: [selfspec-compatibility.json](selfspec-compatibility.json)

## Sampled 3B replication across seeds

Seed 0 comes from the concurrency sweep; seeds 1 and 2 repeat its warmed,
serial, two-token profile on new 200-question sets.

| Seed | Baseline tok/s | Speculative tok/s | Speedup | Acceptance | Accuracy, baseline / spec. |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 85.14 | 124.76 | 1.465× | 80.14% | 78.5% / 80.0% |
| 1 | 88.77 | 138.38 | 1.559× | 80.60% | 81.5% / 80.5% |
| 2 | 91.71 | 136.28 | 1.486× | 79.86% | 82.0% / 79.0% |
| Mean ± SD | 88.54 ± 3.29 | 133.14 ± 7.33 | 1.503× ± 0.049× | 80.20% ± 0.37 pp | 80.67% / 79.83% |

```bash
python scripts/run-sampled-seeds.py
python scripts/audit-drift-study.py sampled-seeds
```

Audit: [sampled-seeds.json](sampled-seeds.json)
