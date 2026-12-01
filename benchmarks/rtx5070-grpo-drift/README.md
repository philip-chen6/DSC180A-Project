# Policy drift and fixed-draft acceptance

Runs use the locked RTX 5070 WSL2 environment in the [setup guide](../../README.md).
The [captured environment](environment.json) records the detected SM120 GPU,
driver, WSL kernel, Python, and package versions. The runs used Ubuntu 24.04.5,
Python 3.12.3, NVIDIA driver 621.01, PyTorch 2.13.0, vLLM 0.32.0,
Transformers 5.19.0, TRL 1.17.1, and PEFT 0.21.2.
The first phase reuses the five 3B BF16 LoRA checkpoints from the
[earlier GRPO study](../rtx5070-grpo/README.md). Later phases use a separately
trained 1.5B policy and compare fixed, refreshed, and live-adapter drafts.

## 3B checkpoint drift

Room in VRAM came from loading one BF16 base and switching the adapter off for
the reference pass. For each checkpoint we sampled at temperature one on the
same held-out questions, then teacher-forced each completion through both
policies. KL and TV use the full vocabulary and are averaged over completion
tokens, including generated EOS. The norm column divides summed Frobenius
norms of scaled LoRA updates by summed norms of the corresponding base
matrices. The acceptance column comes from the separate earlier vLLM
checkpoint benchmark.

| Step | Tokens scored | KL (nats) | Total variation | Sum of unscaled BA norms | Relative scaled update | Fixed-draft acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,075 | 0 | 0% | 0 | 0% | 80.51% |
| 25 | 10,650 | 0.002786 | 1.110% | 2.668 | 0.02950% | 80.08% |
| 50 | 9,969 | 0.003801 | 1.329% | 3.359 | 0.03714% | 80.71% |
| 75 | 10,221 | 0.003433 | 1.223% | 3.518 | 0.03890% | 81.62% |
| 100 | 10,534 | 0.003596 | 1.239% | 3.567 | 0.03944% | 81.20% |

![3B policy drift alongside fixed-draft acceptance](drift-3b.png)

The short run changed the adapter and policy distribution. The observed
distributions remain close on these rollout prefixes, which explains why
this is a limited test of draft staleness. KL varies with the sampled
contexts, and the checkpoint estimates are not a monotonic series.

[Audited 3B results](drift-3b.json) include inference settings, exact
archive hashes, and per-step TRL reward mean, reward standard deviation,
zero-reward-variance fraction, and rollout KL.

```bash
source /home/philip/venvs/dsc180a-gpu/bin/activate
source scripts/activate-gpu.sh
python scripts/measure-policy-drift.py --config config/policy_drift_3b.json
python scripts/audit-drift-study.py drift-3b
```

The first attempt discovered step zero twice, once as the unadapted reference
and once as a saved adapter directory. Checkpoint discovery now keeps a single
unadapted control. The valid step-zero measurement was retained.

## Standalone draft cost

The same 20 held-out questions were timed serially at temperature one with
an excluded warmup and a 0.55 GPU memory budget. The target and every draft
ran in separate processes. This comparison uses the unadapted models.

| Model | Runtime dtype | Kernel | Tokens/sec | Draft cost ratio |
| --- | --- | --- | ---: | ---: |
| Qwen2.5-1.5B-Instruct | BF16 | Dense | 156.75 | — |
| Qwen2.5-1.5B-Instruct AWQ | FP16 | Marlin | 304.06 | 0.5155 |
| Qwen2.5-1.5B-Instruct GPTQ-Int4 | FP16 | Marlin | 296.68 | 0.5283 |
| Qwen2.5-0.5B-Instruct | BF16 | Dense | 377.19 | 0.4156 |

All candidates ran on SM120. The vLLM logs show FP16 activations and Marlin
for both quantized variants. Each cost ratio divides target throughput by
draft throughput. Because these timings include prefill and exclude policy
LoRA overhead, they are proxies for draft cost under speculation. Comparing
these ratios with teacher-forced acceptance yields a speedup prediction.
Actual speculative speedup requires an end-to-end run.

```bash
python run.py draftcost --config config/selfspec_cost_base.json
python scripts/audit-drift-study.py cost
```

[Draft cost audit](draft-cost.json) contains the exact settings, measured
counts and times, runtime precision, kernel, and log hashes.

The repeat served the step-400 adapter on the target, AWQ, and GPTQ models.
The fixed 0.5B draft remained unadapted. All four standalone runs completed.

| Model | Runtime dtype | Kernel | Tokens/sec | Draft cost ratio |
| --- | --- | --- | ---: | ---: |
| 1.5B BF16 target with LoRA | BF16 | Dense | 142.82 | — |
| 1.5B AWQ with LoRA | FP16 | Marlin | 243.03 | 0.5876 |
| 1.5B GPTQ-Int4 with LoRA | FP16 | Marlin | 244.65 | 0.5838 |
| Fixed 0.5B draft | BF16 | Dense | 384.32 | 0.3716 |

These measurements characterize each model in its own engine. The combined
AWQ speculative setup uses a different execution path and failed below.

```bash
python run.py draftcost --config config/selfspec_cost_adapted.json
python scripts/audit-drift-study.py cost-adapted
```

[Adapted draft cost audit](draft-cost-adapted.json) records both runtime
precisions, kernel selection, and measured times and token counts.

## GSM8K difficulty screening

The pinned BF16 1.5B base sampled eight completions each for 1,600 questions
from the GSM8K train split. Sampling used temperature one, a 512-token output
cap, and a vLLM concurrency cap of 64. The vLLM memory budget was 0.55. We kept
questions with at least one correct and one incorrect final numeric answer.

| Candidate questions | Answers scored | Mixed groups kept | All wrong | All correct |
| ---: | ---: | ---: | ---: | ---: |
| 1,600 | 12,800 | 1,152 (72.0%) | 99 | 349 |

The generation calls took 397.69 seconds and emitted 2,249,701 tokens.
The audit recomputed the scores of every saved completion. The selected
[train row IDs](../../data/gsm8k_train_mixed.json) include question fingerprints
so training rejects a changed dataset row. The screening groups determine
eligibility. The policy samples fresh answers during GRPO.
None of the 1,152 selected question texts exactly matched any of the 1,319
GSM8K test questions.

```bash
python scripts/filter-gsm8k-mixed.py --config config/filter_gsm8k_mixed.json
python scripts/audit-drift-study.py filter
python scripts/make-grpo-pilot.py 5e-5
```

[Filter summary](filter-summary.json) preserves the correctness histogram,
model revision, measured token/time totals, and source provenance.

## 1.5B GRPO pilots

The pilots use the screened training rows and the pinned BF16 policy. Rank-16
LoRA targets all attention and MLP projections. Four groups of eight sampled
answers feed each optimizer step using microbatch size two and gradient
accumulation of 16. The KL penalty coefficient is 0.04. Transformers generates
the training rollouts. This avoids the in-place LoRA merge and unmerge in the
installed TRL vLLM weight-sync path, which can round the frozen BF16 weights.

| Learning rate | Steps | First 10 mean reward | Last 10 mean reward | Identical-reward groups | Wall time | Peak allocated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5e-5 | 30 | 0.6813 | 0.6406 | 30.0% | 941.57 s | 4.12 GiB |
| 1e-4 | 30 | 0.6813 | 0.6688 | 25.8% | 973.23 s | 4.12 GiB |

The first pilot produced many more mixed groups than the earlier 3B run.
Its closing online reward window did not improve over the opening window,
which triggered the higher learning-rate pilot. The online reward windows
use different training questions and serve as pilot diagnostics.

The fresh full run uses 1e-4. The two pilots started from the same adapter
hash and had equal first-window reward. The higher rate had a smaller reward
decrease and fewer identical-reward groups. Its final-window rollout KL was
0.02428 versus 0.01096 at the lower rate. Those diagnostics support the
higher rate for the drift study. Neither pilot showed a rising online reward
curve.

```bash
python scripts/make-grpo-pilot.py 5e-5
python run.py train_grpo --config .cache/gpu-validation/grpo-drift-pilot-5e-5.json
python scripts/audit-drift-study.py pilot --rate 5e-5
python scripts/make-grpo-pilot.py 1e-4
python run.py train_grpo --config .cache/gpu-validation/grpo-drift-pilot-1e-4.json
python scripts/audit-drift-study.py pilot --rate 1e-4
```

[5e-5 metrics](pilot-5e-5.json) and [figure](pilot-5e-5-reward-and-signal.png).
[1e-4 metrics](pilot-1e-4.json) and [figure](pilot-1e-4-reward-and-signal.png).

## Full training and resume

The full recipe uses the unchanged parameters in
[`config/train_grpo_drift.json`](../../config/train_grpo_drift.json).
Training was stopped after reporting step 106 and resumed from the complete
step-100 checkpoint. The first resume attempt exposed a Transformers adapter
loading issue. The presence of the frozen `ref/` folder makes the loader
look only in adapter subdirectories, skipping the trained policy at the
checkpoint root. We archived that attempt and provided an identical policy
copy under `default/`. The original weights, optimizer, scheduler, RNG state,
dataset, and training code were retained.

```bash
python scripts/prepare-grpo-resume.py --config config/train_grpo_drift.json \
    --step 100 --archive paused-metrics
python run.py train_grpo --config config/train_grpo_drift.json
```

For a fresh run, use the training command directly. The preparation script is
for a stopped run with an existing checkpoint and uses a new archive directory.

The next process stopped after logging step 160, and Windows later reported
an unexpected shutdown. We archived its logs and used the same preparation
procedure at checkpoint 150. The first replayed rollout step matched its
previous reward, KL, token count, and mean completion length. Later sampled
rollouts can differ between attempts.

The next requested pause stopped immediately after checkpoint 350 was saved.
The final segment used the same resume preparation, from checkpoint 350.

Training finished at step 400 with all nine planned checkpoints. The audit
checked the complete optimizer-step sequence and verified that every frozen
reference adapter matched the initial weights. The trainable adapter changed.

| Full-run metric | Measured value |
| --- | ---: |
| Sum of step times, excluding pauses and rejected attempts | 3 h 18 min 9 s |
| Median optimizer step | 29.05 s |
| Mean rollout reward | 0.7784 |
| First 10 / last 10 rollout mean reward | 0.6781 / 0.8031 |
| Groups with identical rewards | 39.5% |
| Mean logged rollout KL | 0.02114 |
| Completions reaching the length cap | 0.77% |

Each training window contains different sampled questions and responses. These
means describe training behavior. The held-out study below measures accuracy
and policy drift on fixed test questions.

[Training audit](training.json) · [Reward and mixed-group signal](training-reward-and-signal.png)

## Teacher-forced draft acceptance

For each of the nine policy checkpoints, the target sampled one completion
per held-out question on the same 50-question GSM8K test set. Each variant
scored those same completion prefixes. Expected acceptance is the token-weighted
average of `sum(min(p, q))` over the target and draft distributions. The shaded
bands are sequence-bootstrap intervals. All 63 comparisons completed, including
NF4. RTN weights are quantized then dequantized for this measurement.

| Draft variant | Step 0 | Step 400 | Predicted speedup at step 400, draft length 2 |
| --- | ---: | ---: | ---: |
| RTN4, live LoRA | 86.83% | 91.23% | 1.351× |
| RTN4, no adapter | 86.83% | 89.80% | 1.332× |
| RTN4, refresh every 100 steps | 86.83% | 91.23% | 1.351× |
| RTN8, live LoRA | 98.56% | 99.13% | — |
| NF4, live LoRA | 89.50% | 93.30% | — |
| Fixed Qwen2.5-0.5B | 75.84% | 83.23% | 1.379× |
| Same BF16 base, no adapter | 100.00% | 96.21% | — |

The same-model BF16 control lost 3.79 percentage points by step 400.
That isolates policy drift from quantization. The separate 0.5B model's
agreement increased on the trained policy's sampled prefixes. Live LoRA
raised RTN4 acceptance by 1.43 points over the no-adapter RTN4 draft at
step 400 on the same prefixes. Refreshing at step 400 selects the live
adapter at that checkpoint, so their values are identical there.
The unadapted AWQ timing and RTN4 acceptance yield a cost-model prediction.
The cheaper standalone 0.5B draft can be competitive in that model despite
lower acceptance. The GPU timing runs test actual throughput separately.

![Grounded acceptance comparison across the policy checkpoints](teacher-forced-acceptance.png)

```bash
python run.py acceptance --config config/selfspec_acceptance_drift.json
python scripts/audit-drift-study.py acceptance
```

[Teacher-forced acceptance audit](teacher-forced-acceptance.json) includes
the source and adapter hashes, every checkpoint, and the cost model predictions.

## Exact 1.5B policy drift

Full-vocabulary KL and TV compare the adapted BF16 policy with its unadapted
base by toggling the adapter. Each checkpoint samples from the same held-out
questions. The prefixes for this sweep are sampled separately from the
teacher-forced ablation, so the two overlap estimates can differ slightly.

| Step | Tokens scored | KL (nats) | Total variation | Relative scaled LoRA norm |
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

The final 1.5B policy moved more from its own base than the short 3B policy
did from its base. The LoRA norm rose while measured KL and TV fluctuated.
A larger weight update did not imply steadily worsening token distribution
overlap on the sampled prefixes.

![Token distribution and adapter-norm drift](drift-1.5b.png)

```bash
python scripts/measure-policy-drift.py --config config/policy_drift_1.5b.json
python scripts/audit-drift-study.py drift-1.5b
```

[Exact 1.5B drift audit](drift-1.5b.json) preserves the token counts, full
norm measurements, training logs, and archive hashes.

## End-to-end vLLM checkpoint benchmarks

Each merged BF16 checkpoint uses the same 100 held-out GSM8K questions
in both arms. The fixed 0.5B draft uses two speculative tokens, temperature
one, and concurrency one. Both arms use optimized execution and an excluded
warmup at a 0.55 GPU memory budget and 2,048-token context. The audit
recomputed correctness from all 18 completion archives.

| Step | Baseline tok/s | Speculative tok/s | Speedup | Acceptance | Mean length | Accuracy, baseline / speculative |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 163.10 | 143.60 | 0.880× | 78.95% | 2.579 | 57% / 50% |
| 50 | 164.26 | 157.87 | 0.961× | 83.57% | 2.671 | 71% / 68% |
| 100 | 163.57 | 164.37 | 1.005× | 81.97% | 2.639 | 73% / 67% |
| 150 | 164.17 | 152.16 | 0.927× | 81.74% | 2.635 | 73% / 73% |
| 200 | 164.06 | 153.55 | 0.936× | 80.74% | 2.615 | 76% / 72% |
| 250 | 164.26 | 155.94 | 0.949× | 81.79% | 2.636 | 75% / 74% |
| 300 | 164.61 | 149.20 | 0.906× | 82.26% | 2.645 | 77% / 78% |
| 350 | 164.03 | 151.16 | 0.922× | 82.38% | 2.648 | 69% / 71% |
| 400 | 163.56 | 154.42 | 0.944× | 81.98% | 2.640 | 73% / 75% |

The fixed draft's acceptance was higher at the final checkpoint than at
step zero, consistent with the teacher-forced comparison. End-to-end
throughput stayed close to or below baseline, with one result within half a
percent of break-even. At step 400, the model predicted 1.379× for two draft
tokens from the standalone draft cost and teacher-forced acceptance, while
vLLM measured 0.944×. The simple cost model omits the actual costs of
multi-token verification and engine orchestration, and its inputs use
separately sampled workloads. It cannot establish actual speedup.

![Measured checkpoint acceptance, throughput, and accuracy](vllm-checkpoints.png)

```bash
python run.py staleness --config config/staleness_drift.json
python scripts/audit-drift-study.py staleness
```

[vLLM checkpoint audit](vllm-checkpoints.json) has actual counts, times,
draft/prompt hashes, and hashes of the local completion archives.

## Live LoRA with an AWQ speculative draft

The greedy check loaded the step-400 adapter on the 1.5B target. The baseline
generated successfully. The speculative engine failed during initialization
in the draft's `auto_awq.py` quantized linear layer. The kernel reported
`expected scalar type Half but found BFloat16` and the check exited with code 1.

```bash
python run.py check --config config/selfspec_check_drift.json \
    --outputs results/grpo-drift-selfspec/check.json
python scripts/audit-drift-study.py selfspec-check --exit-code 1
```

The [compatibility audit](selfspec-compatibility.json) records the full error
and log hash. The startup failure left greedy agreement and draft adapter
routing untested. The sampled run required a passing greedy check and was
skipped. This stack produced no end-to-end AWQ speculative acceptance or
throughput measurement.

## Sampled 3B replication across seeds

The serial, warmed concurrency sweep supplied seed zero. Seeds one and two
repeat that profile using the BF16 3B target, fixed 0.5B draft, two probabilistic
proposals, temperature and top-p both one, and 200 held-out questions per seed.
Both arms use optimized execution, 2,048-token context, and a 0.70 GPU memory
budget. The seed changes the question subset and sampling randomness. Each
baseline and speculative pair uses identical questions and decoding settings.

| Seed | Baseline tok/s | Speculative tok/s | Speedup | Mean acceptance length | Acceptance | Accuracy, baseline / speculative |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 85.14 | 124.76 | 1.465× | 2.603 | 80.14% | 78.5% / 80.0% |
| 1 | 88.77 | 138.38 | 1.559× | 2.612 | 80.60% | 81.5% / 80.5% |
| 2 | 91.71 | 136.28 | 1.486× | 2.597 | 79.86% | 82.0% / 79.0% |
| Mean ± sample SD | 88.54 ± 3.29 | 133.14 ± 7.33 | 1.503× ± 0.049× | 2.604 ± 0.007 | 80.20% ± 0.37 pp | 80.67% ± 1.89 pp / 79.83% ± 0.76 pp |

Mean acceptance length includes the target token emitted after verification.
The speedup mean averages the three pairwise ratios. All three pairs accelerated.
Accuracy varied across these sampled question sets and completions. The three
replicates provide a spread estimate for this profile.

```bash
python scripts/run-sampled-seeds.py
python scripts/audit-drift-study.py sampled-seeds
```

The [seed summary](sampled-seeds.json) records the six archive hashes, paired
question fingerprints, exact measurements, and the aggregate statistics.

## Independent 1.5B endpoint replication

Seed one selected a second set of 100 held-out questions and changed the
sampling seed. Both checkpoints and both inference arms use that same set.
Model revisions, two-token draft length, and the warmed serial inference
profile match the primary checkpoint run.

| Step | Baseline tok/s | Speculative tok/s | Speedup | Acceptance | Mean length | Accuracy, baseline / speculative |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 171.64 | 159.54 | 0.929× | 78.84% | 2.577 | 57% / 47% |
| 400 | 172.08 | 162.34 | 0.943× | 82.50% | 2.650 | 67% / 65% |

Both seeds showed higher fixed-draft acceptance at step 400 and a slowdown
of about 6% at that checkpoint. Numeric-answer accuracy increased from
step zero within each arm and seed. Accuracy comparisons between arms vary
across these finite samples.

```bash
python run.py staleness --config config/staleness_drift_endpoints_seed1.json
python scripts/audit-drift-study.py staleness-seed
```

[Endpoint audit](vllm-endpoints-seed1.json) · [Endpoint comparison](vllm-endpoints-seed1.png)

## Repository changes for this study

- `src/selfspec.py` keeps one unadapted step-zero record, accepts pinned model revisions, and saves completed acceptance rows atomically. Resume verifies prompt and adapter fingerprints. An optional NF4 failure can be archived without dropping the other variants.
- `src/train_grpo.py` accepts an optional verified train-row list. The resume script supplies the existing policy adapter in the directory layout expected by Transformers.
- `draftcost` keeps each completed model's archive and logs failures. `plot` requires real benchmark records and reports a missing input clearly.
