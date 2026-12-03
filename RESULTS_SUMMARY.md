# Speculative decoding results for the capstone report

The RTX 5070 benchmarks compare Qwen2.5 policies on held-out GSM8K prompts.
Throughput is generated output tokens divided by measured generation time.
Every speedup uses the corresponding baseline for its own profile.

| Measured comparison                                | Baseline tok/s | Speculative tok/s |         Speedup | Source JSON                                                                       |
| -------------------------------------------------- | -------------: | ----------------: | --------------: | --------------------------------------------------------------------------------- |
| 1.5B greedy                                        |          65.80 |             73.45 |          1.116× | [GPU inference summary](benchmarks/rtx5070-gsm8k/summary.json)                    |
| 1.5B sampled, original profile                     |          69.43 |             56.51 |          0.814× | [GPU inference summary](benchmarks/rtx5070-gsm8k/summary.json)                    |
| 3B greedy                                          |          39.71 |             63.21 |          1.592× | [GPU inference summary](benchmarks/rtx5070-gsm8k/summary.json)                    |
| 3B optimized sampling, two draft tokens            |          81.60 |            118.87 |          1.457× | [GPU inference summary](benchmarks/rtx5070-gsm8k/summary.json)                    |
| Warmed 3B sweep, concurrency one, two draft tokens |          85.14 |            124.76 |          1.465× | [Batch sweep](benchmarks/rtx5070-batch-sweep/summary.json)                        |
| Warmed 3B sweep, concurrency 32, two draft tokens  |        1908.57 |           2121.33 |          1.111× | [Batch sweep](benchmarks/rtx5070-batch-sweep/summary.json)                        |
| Warmed 3B sampling, concurrency one, three seeds   |   88.54 ± 3.29 |     133.14 ± 7.33 | 1.503× ± 0.049× | [Seed audit](benchmarks/rtx5070-grpo-drift/sampled-seeds.json)                    |
| 3B LoRA checkpoint zero, fixed draft               |          84.65 |            125.35 |          1.481× | [3B checkpoint results](benchmarks/rtx5070-grpo/checkpoint-summary.json)          |
| 3B LoRA checkpoint 100, fixed draft                |          84.67 |            128.90 |          1.522× | [3B checkpoint results](benchmarks/rtx5070-grpo/checkpoint-summary.json)          |
| 1.5B LoRA checkpoint zero, fixed draft             |         163.10 |            143.60 |          0.880× | [1.5B vLLM checkpoint audit](benchmarks/rtx5070-grpo-drift/vllm-checkpoints.json) |
| 1.5B LoRA checkpoint 400, fixed draft              |         163.56 |            154.42 |          0.944× | [1.5B vLLM checkpoint audit](benchmarks/rtx5070-grpo-drift/vllm-checkpoints.json) |

Use the warmed sweep's own controls when comparing concurrency. Historical
profiles changed model size, proposal sampling, execution mode, warmup, or
other engine settings. They do not form one controlled ablation.

## Figures

- [Batch sweep](benchmarks/rtx5070-batch-sweep/comparison.png) plots aggregate throughput and relative speedup by concurrency cap and draft length.
- [3B checkpoint evaluation](benchmarks/rtx5070-grpo/comparison.png) plots acceptance, speedup, and numeric-answer accuracy after training.
- [3B training reward](benchmarks/rtx5070-grpo/reward.png) shows noisy training rollouts and a moving average.
- [3B exact policy drift](benchmarks/rtx5070-grpo-drift/drift-3b.png) plots KL, TV, LoRA norm, and fixed-draft acceptance across checkpoints.
- [1.5B training reward and signal](benchmarks/rtx5070-grpo-drift/training-reward-and-signal.png) shows online reward and identical-reward groups over the full run.
- [Teacher-forced acceptance](benchmarks/rtx5070-grpo-drift/teacher-forced-acceptance.png) compares seven drafts on shared prefixes within each checkpoint.
- [1.5B exact policy drift](benchmarks/rtx5070-grpo-drift/drift-1.5b.png) compares the 400-step policy with its own BF16 base.
- [1.5B vLLM checkpoint timings](benchmarks/rtx5070-grpo-drift/vllm-checkpoints.png) plots acceptance, speedup, and numeric-answer accuracy on the fixed test set.
- [Second-seed 1.5B endpoints](benchmarks/rtx5070-grpo-drift/vllm-endpoints-seed1.png) repeats the performance and accuracy measurements on a second set of test questions.

## Claims we can make

- Two-token speculation accelerated sampled 3B inference at every tested cap. Its relative gain shrank with concurrency even though acceptance stayed near 80%.
- The warmed, serial 3B profile accelerated every seed. Across three 200-question pairs, speedup averaged 1.503× ± 0.049× and acceptance averaged 80.20% ± 0.37 percentage points, both mean ± sample SD. [Seed audit](benchmarks/rtx5070-grpo-drift/sampled-seeds.json)
- The short 3B LoRA run finished with fixed-draft acceptance of 81.20%, versus 80.51% at step zero. The measured regime showed no sustained drop.
- At the final 3B checkpoint, mean policy KL was 0.00360 nats and TV was 1.24% over the sampled completion positions. The summed scaled LoRA update norm was 0.0394% of the corresponding base-weight norm. [Drift audit](benchmarks/rtx5070-grpo-drift/drift-3b.json)
- Standalone draft time per token relative to the 1.5B BF16 target was 0.516× for AWQ, 0.528× for GPTQ, and 0.416× for the 0.5B draft. Both quantized candidates ran with Marlin. [Draft cost audit](benchmarks/rtx5070-grpo-drift/draft-cost.json)
- With the final LoRA served on the target and quantized models, the standalone cost ratios were 0.588× for AWQ, 0.584× for GPTQ, and 0.372× for the fixed 0.5B draft. [Adapted draft cost audit](benchmarks/rtx5070-grpo-drift/draft-cost-adapted.json)
- The 1.5B run completed 400 steps. Identical-reward groups fell to 39.5% compared with 79% in the prior 3B setup. The recipe also changed the model, group size, question selection, and learning rate. [Training audit](benchmarks/rtx5070-grpo-drift/training.json)
- At step 400, teacher-forced acceptance was 96.21% against the original BF16 base, 83.23% for the fixed 0.5B draft, and 91.23% versus 89.80% for RTN4 with versus without the live adapter. [Acceptance audit](benchmarks/rtx5070-grpo-drift/teacher-forced-acceptance.json)
- The final 1.5B checkpoint reached 0.01587 KL and 3.91% TV. The policy drifted, but the separate 0.5B draft gained agreement on the sampled evaluation prefixes. [Drift audit](benchmarks/rtx5070-grpo-drift/drift-1.5b.json)
- For the 1.5B target, measured vLLM acceptance rose from 78.95% to 81.98%. Actual throughput stayed at or below break-even within the resolution of these runs, despite the simplified model predicting 1.379× at the final checkpoint. [Timing and acceptance results](benchmarks/rtx5070-grpo-drift/vllm-checkpoints.json)
- The second 1.5B seed gave the same endpoint pattern. Acceptance rose from 78.84% to 82.50%, and final speculative throughput was 0.943× baseline. [Endpoint audit](benchmarks/rtx5070-grpo-drift/vllm-endpoints-seed1.json)
- The vLLM greedy check with the step-400 LoRA and an AWQ draft stopped during speculative engine startup. The AWQ kernel received BF16 where it expected FP16. [Compatibility audit](benchmarks/rtx5070-grpo-drift/selfspec-compatibility.json)

## Claims we cannot make

- The single-seed accuracy differences do not establish an accuracy gain or loss. The speculative rejection sampler targets the same distribution, and a finite sample of answers can yield different scores.
- The decoding ratios are not end-to-end RL training speedups. The benchmark measures generation on saved policies, and training used ordinary rollout generation.
- Standalone timing does not isolate the exact incremental cost of a draft inside a speculative engine. It includes prefill, and each model uses its own engine.
- Stability over these short LoRA runs on GSM8K does not establish stability after much larger policy shifts.
- We have not verified that vLLM applies the target LoRA adapter in the AWQ draft. The startup failure prevented checking greedy agreement or sampled acceptance.

## Next experiments (Quarter 2)

- Use a model with a released DFlash block-diffusion drafter (Qwen3.5-4B, or 9B / Gemma 4 12B if memory allows) and a harder math benchmark with longer responses.
- Measure how a frozen DFlash drafter's acceptance changes across GRPO checkpoints, alongside measured policy drift.
- If acceptance falls, compare drafter co-training strategies that fit on one consumer GPU: periodic refresh, refresh triggered by an acceptance drop, and online co-training.
- Measure real rollout time per GRPO step, including speculating only in the long tail.
