# RTX 5070 batch and GRPO study

Completed November 24, 2026. All figures use measured GPU results. Experiments
use Qwen2.5-3B-Instruct as target and Qwen2.5-0.5B-Instruct as the fixed draft,
BF16, temperature 1, top_p 1, seed 0, and up to 512 completion tokens.

![Study overview](study-overview.png)

## Findings

**Batching reduces the relative advantage of speculation.** Two-token drafting
remained faster at every tested concurrency cap, but speedup fell from 1.465x
to 1.111x. Absolute throughput rose to 2,121 tokens/sec. Acceptance stayed near
80%, so worsening draft acceptance does not explain the shrinking speedup.
Five-token drafting was approximately break-even at concurrency 16 and 32.

**This short GRPO run did not make the draft stale.** Acceptance was 80.51% at
step zero and 81.20% at step 100, with a range of 80.08%-81.62% across saved
checkpoints. Speedup remained 1.48x-1.52x. This establishes a working training
and checkpoint-evaluation pipeline; a larger policy shift is needed to test
whether a fixed draft eventually loses substantial acceptance.

**Accuracy is inconclusive.** Final sampled accuracy was 80% baseline and 79%
speculative, versus 78% and 84% before training. These are 100 single-answer
trials per condition with one seed, not evidence of an accuracy gain or loss.
Checkpoints reuse the same questions and seeds, so they are not independent
replications. The training reward curve also sees different questions at each
step and should not be read as a held-out learning curve.

## Batch sweep

200 fixed GSM8K test questions per run; all 15 cases completed. `batch_size`
is a concurrency cap: for caps above one, all 200 requests are queued once,
including the final draining requests. All arms have excluded synthetic
warmup and a prefix-cache reset. These are fresh controls; historical timings
without that explicit warmup are kept separate.

| Concurrency | Draft tokens | Baseline tok/s | Specdec tok/s | Speedup | Acceptance length | Acceptance rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 85.14 | 124.76 | 1.465x | 2.603 | 80.14% |
| 1 | 5 | 85.14 | 101.12 | 1.188x | 4.242 | 64.85% |
| 4 | 2 | 309.57 | 452.44 | 1.462x | 2.603 | 80.16% |
| 4 | 5 | 309.57 | 346.27 | 1.119x | 4.225 | 64.49% |
| 8 | 2 | 607.34 | 810.18 | 1.334x | 2.592 | 79.60% |
| 8 | 5 | 607.34 | 703.53 | 1.158x | 4.196 | 63.92% |
| 16 | 2 | 1139.46 | 1436.90 | 1.261x | 2.596 | 79.78% |
| 16 | 5 | 1139.46 | 1132.07 | 0.994x | 4.225 | 64.49% |
| 32 | 2 | 1908.57 | 2121.33 | 1.111x | 2.594 | 79.72% |
| 32 | 5 | 1908.57 | 1940.22 | 1.017x | 4.240 | 64.80% |

Shared vLLM settings: `gpu_memory_utilization=0.7`, `max_model_len=2048`,
`max_num_batched_tokens=2048`, prefix caching enabled, compilation/CUDA graphs
enabled, and `VLLM_BATCH_INVARIANT=0`. The longest test prompt was 192 tokens,
704 with its output allowance. An initial 1,024-context compiled preflight
failed; the validated 2,048-context profile passed. No driver/package changes
or memory skips were needed. See the [batch summary](../rtx5070-batch-sweep/summary.json)
and [throughput/speedup plot](../rtx5070-batch-sweep/comparison.png).

Batched `mean_latency_s` is wall time divided by prompt count, not user response
latency. Native request timestamps were unavailable in this vLLM runner.
Throughput uses generated token IDs divided by measured generation wall time.

## GRPO training and fixed-draft evaluation

The policy was trained in BF16 with rank-16 LoRA on q/k/v/o and gate/up/down
projections: 29,933,568 trainable parameters, alpha 32, dropout zero. Settings:
four sampled generations for one prompt per optimizer step, gradient
accumulation four, learning rate 2e-5 with linear decay and five warmup steps,
KL coefficient 0.04, gradient checkpointing, and AdamW. The existing numeric
reward and chat prompt functions were reused without changes. The configured
1,024-question train subset has no question-text overlap with the test set;
100 optimizer steps consume 100 prompt groups, not a full pass over that subset.

Transformers generated training rollouts with KV caching. TRL's default
colocated vLLM would retain a second BF16 3B policy copy; both copies alone
exceed the GPU memory available after desktop usage. No quantization or
smaller-policy fallback was used. Speculation is used only after training.

The five-step smoke passed before the fresh full run: 13.17-second steady
median, 6.65 GiB peak allocated, and changed adapter weights. Its estimate was
reported before starting full training. The full 100 steps took 24m46s, with
6.72 GiB peak allocated and 7.18 GiB reserved. All five adapters plus optimizer
states at trained checkpoints were saved; 98 steps had nonzero gradients.
Those include KL gradients: 79% of groups had identical correctness rewards.
Mean training reward was 0.865, mean rollout KL 0.00413, and 1.25% of
completions reached the cap. These settings produced a modest policy shift.

Each saved adapter was merged into the same pinned base and evaluated on the
same 100 GSM8K test questions, once baseline and once with sampled two-token
drafting, at concurrency one. Warmup and resource settings match across arms.

| Step | Baseline tok/s | Specdec tok/s | Speedup | Mean latency baseline / spec (s) | Acceptance length | Acceptance rate | Accuracy baseline / spec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 84.65 | 125.35 | 1.481x | 2.523 / 1.655 | 2.610 | 80.51% | 78% / 84% |
| 25 | 84.66 | 128.06 | 1.513x | 2.517 / 1.631 | 2.602 | 80.08% | 80% / 86% |
| 50 | 84.53 | 127.61 | 1.510x | 2.343 / 1.604 | 2.614 | 80.71% | 79% / 85% |
| 75 | 84.49 | 128.62 | 1.522x | 2.527 / 1.704 | 2.632 | 81.62% | 83% / 82% |
| 100 | 84.67 | 128.90 | 1.522x | 2.570 / 1.659 | 2.624 | 81.20% | 80% / 79% |

Acceptance length is one correction/bonus token plus the average accepted
draft tokens per speculative round. Each speedup uses that checkpoint's own
baseline. Small timing/accuracy differences have no repeated-trial confidence
intervals. These evaluations do not measure end-to-end GRPO acceleration.

## Reproduce and inspect

Tested stack: Ubuntu 24.04 under WSL2, Python 3.12.3, RTX 5070 12GB SM120,
PyTorch 2.13.0+cu130, vLLM 0.32.0, Transformers 5.19.0, TRL 1.17.1, and
PEFT 0.21.2. Use the root README's tested install and locked requirements.

```bash
source /home/philip/venvs/dsc180a-gpu/bin/activate
source scripts/activate-gpu.sh
python run.py test
python run.py sweep
python run.py train_grpo --config config/grpo_smoke.json
python run.py train_grpo
python run.py staleness
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/export-grpo-results.py
```

Change the venv path for a teammate's machine. Configs are `config/sweep.json`,
`config/grpo.json`, and `config/staleness.json`. Optional separate staleness
smoke settings are also supplied. Completed archives are reused only when
source/settings still match; change output directories for new experiments.

The [full summary](summary.json) contains every checkpoint's metrics, training
reward logs, source/package provenance, and adapter/draft/archive hashes.
The [compact checkpoint table](checkpoint-summary.json) and
[training summary](training-summary.json) provide smaller exports.
Plots: [checkpoint curves](comparison.png), [training reward](reward.png),
[training rollout KL](policy-drift.png), and the combined figure above.
Raw answers/logs remain under `results/batch_sweep/` and
`results/staleness-3b/`; adapters under `checkpoints/grpo-3b/`. They are ignored
by Git. All merged models were retained; 102.3 GiB disk space remained.

Validation: all 107 CPU tests passed; every saved accuracy was independently
recomputed; inputs, precision, optimized execution, and warmup exclusion were
checked. All five frozen-reference adapter hashes match the initial adapter.
The draft weight hash matched before/after evaluation. Every step-zero merged
tensor matched the base exactly. Figures were visually inspected. The study
used one seed, short LoRA training, and one sampled answer per test condition;
larger policy shifts and multiple seeds are needed for broader claims.
