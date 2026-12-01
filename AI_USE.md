# AI Use Disclosure

## Author Contributions

### Report Writing
The authors established the initial research question, compared hardware settings, and planned experimental contributions. We supplied the writing of the introduction, relevant sources for bibliography entries, and all figures and diagrams used in the report.

### Code Drafting and Verification
The authors provided co-drafted prompts and strict requirements for code generation to code agents (ChatGPT, Claude). Specific prompts expand over the following categories:

- *Data Contracts*: Enforcing strict Python typing and JSON schema validation for the metrics.py pipeline.

- *Visualization*: Specifying dual-axis matplotlib configurations to accurately plot tokens-per-second against draft acceptance rates.

- *Environment Constraints*: Providing explicit hardware bounds (12GB VRAM, RTX 5070, Linux) to generate conflict-free, pinned requirements.txt files for PyTorch and vLLM.

They also connected the generated functions to the repository’s actual entry points, checking argument names, configuration, tokenization, model loading, output formats, and checkpoint paths. Then, they manually ran the pipeline from the README documented commands. Lastly, the authors closely reviewed each other's implementation and figured out how each part works together for a bigger picture view of the repository.

## AI Contributions

### Technical Review & Writing
ChatGPT and Claude reviewed supplied introduction, fact-checking and suggesting rephrasings of some of the concepts. The specific prompt(s) asked ChatGPT to read over the current report sections according to pasted course guidelines and deliver constructive but strict feedback. 

ChatGPT helped with concepts including: qualifying when autoregressive decoding is limited by memory bandwidth, explaining that exact speculative sampling requires an acceptance and correction procedure, and presenting reduced draft acceptance during RL as a possible outcome to measure. These outputs were used as drafting assistance when writing the next iterations of the report drafts.

### Citation Assistance
ChatGPT compared the existing relevant literature with compiled bibliography against claims in the text. We prompted it to check for any possible hallucinations or misattributions on our part.

### LaTeX Editing
ChatGPT helped with LaTeX formatting to insert figures and math.

### Code
AI tools generated substantial portions of the implementation based on the aforementioned prompts and requirements provided by the authors. Subsequent iterations, if any problems were found, were also performed by code agents, held to standards set by authors.

### GPU Validation and Sampled Benchmarks

At Philip's direction, Codex configured Ubuntu under WSL2, installed and pinned
the venv GPU stack, diagnosed compiler/linker failures, and ran the pipeline on
the RTX 5070. It added exact-output archives, GPU memory controls, a shared
batch-invariant execution setting, and sampled benchmark/evaluation targets.
No NVIDIA driver or system CUDA changes were made. Teammate-owned data, reward,
and metrics logic was retained.

Verification includes 75 passing CPU tests, a real vLLM draft-model smoke test,
exact greedy output comparisons, and matched 20-question greedy and sampled
GSM8K runs. Full 200-question greedy and sampled generation and evaluation runs
also completed for the initial 1.5B target. All greedy outputs matched between
modes; each sampled mode's
evaluation reproduced its own generation outputs exactly. Sampled outputs
were allowed to differ across modes. The saved
completions were rescored with the existing reward function, and prompt
alignment and acceptance metric ranges were checked. Plots were generated
from the real results history and visually inspected.

Codex then tested a 3B target with the same 0.5B draft and five-token draft
length. A greedy correctness gate passed, and sampled evaluations on 20 and
200 questions measured a speedup against the 3B baseline. A full 200-question
greedy comparison also completed, with 0/200 string differences and 83.5%
accuracy in both modes. The full runs retained
per-mode completion archives, source/config checksums, audited scores, and an
environment snapshot. Its artifacts and plots were saved in the main project
folder; no source data, reward, or metrics logic changes were needed.
The combined figures compare all four 3B modes and both target sizes' measured
greedy and sampled throughput ratios.

The README records the final results and reproducible setup. These experiments
use one completion per question at concurrency one, without an RL training
loop. Small sampled accuracy differences do not establish a distributional
change, and the heuristic answer parser remains a validation limitation.

At Philip's direction, Codex subsequently separated performance execution
from the greedy correctness profile: the activation helper defaults to normal
vLLM execution, while `check` enables batch invariance for the exact comparison.
It added forwarding for probabilistic draft proposals without changing target
sampling, and updated paired evaluation and correctness config filtering.
All 83 CPU tests passed, including proposal forwarding, sampled paired
evaluation, and restoration of the benchmark environment after `check`.
Earlier GPU results retain their batch-invariant, greedy-proposal provenance.
The new 3B/0.5B BF16 profile passed its GPU greedy gate (0/3 differences) and
optimized 20-question sampled evaluations. Throughput was 79.00 tokens/sec
for baseline and 102.19 for speculative decoding, a 1.294x ratio. Runtime logs
confirmed torch.compile and CUDA graphs, with batch invariance off for both
timing arms. Saved completion scores, input alignment, config/source hashes,
and acceptance ranges were audited, and the real-data plot was inspected.
The matched 200-question optimized comparison also completed: 81.60 tokens/sec
baseline versus 101.34 with sampled draft proposals (1.242x). Accuracy was
157/200 and 154/200 respectively. Saved completions were rescored, question
alignment and source/config hashes checked, and engine logs verified BF16,
active compilation and CUDA graphs, with batch invariance off in both timing
arms. The one heuristic answer-audit flag was a valid final answer and needed
no scorer change. Exact output archives, the environment snapshot, an audited
summary, and a real-data plot were retained. This comparison changes both
execution profile and proposal strategy; it does not isolate their individual
effects or establish an accuracy change from the single sample.

At Philip's request, Codex merged the 31 GPU validation commits into local
`main` by fast-forward; all 83 CPU tests passed on `main`, and nothing was
pushed. It then resumed the requested sampled draft-length sweep with the
same optimized BF16 models and decoding settings. Config copies tested
lengths 1, 2, 3, and 8 on 20 questions, reusing source/config-matched archived
baseline and length-5 references. Length 2 led at 114.92 tokens/sec versus
102.19 for length 5, and was selected by throughput for a full confirmation.
All preflight archives were rescored and checked for matching inputs,
runtime settings, metric ranges, and source hashes. The real-data sweep plot
was visually inspected. These preflights are single-seed measurements and do
not establish an accuracy improvement or a global optimal draft length.
Length 2 then passed the strict GPU greedy check with 0/3 differences and
completed a 200-question sampled confirmation at 118.87 tokens/sec, versus
81.60 for the archived matched baseline and 101.34 for the length-5 reference.
The resulting throughput ratios were 1.457x baseline and 1.173x length 5.
Accuracy was 160/200, compared with 157/200 and 154/200 for those references.
Scores, inputs, source/config hashes, compilation/CUDA graph execution,
precision, and acceptance metrics were audited. The length-2 output archive
introduced no heuristic answer-audit flags. The README recommends two draft
tokens for this measured workload while retaining all reference profiles and
their provenance. This remains fixed-model inference at concurrency one;
the comparison uses archived references and does not claim repeated-timing
confidence, a global optimum, or an accuracy improvement.
For the requested publication to `main`, Codex exported a compact versioned
JSON summary of the audited comparisons and copied the two key plots into
`benchmarks/rtx5070-gsm8k/`. The export preserves measured values, runtime
distinctions, reference provenance, and limitations; copied plots were checked
against their original file hashes. Larger raw completion archives and logs
remain local under the existing ignore rules.

At Philip's direction, Codex added a controlled batch-concurrency experiment
before beginning RL training. It extended generation with an optional queued
batch path, explicit warmup exclusion, concurrency and token/wall-time fields,
and a distinction between amortized service time and request response latency.
New experiment helpers preserve each mode independently, validate saved
rewards/settings on resume, and skip only actual memory failures. The sweep
compares baseline against draft lengths 2 and 5 at concurrency 1, 4, 8, 16,
and 32 with real-data throughput/speedup plots. All 98 CPU tests passed before
GPU preflight. No teammate-owned data, reward, or metrics logic changed.
The initial shorter-context speculative preflight failed in compiled engine
warmup with an illegal memory access. Its completed baseline and failure log
were retained. Restoring the previously validated 2,048-token context passed
the same speculative probe; the shared sweep config uses that context for
both arms. No installation, driver, or system CUDA changes were made.
The restored-context queued GPU preflight passed baseline and both draft
lengths at concurrency 4 and 32, with eight measured questions and warmup
excluded. Prepared GRPO/LoRA and fixed-draft checkpoint-evaluation modules
use the existing prompt/reward functions and retain step-zero adapters.
Their pure reward, checkpoint, and path contracts brought the CPU suite to
104 passing tests. RL training has not started at this checkpoint; the full
batch sweep is the next GPU stage, as requested.
The full sweep's warmed concurrency-one runs completed at 85.14 tokens/sec
baseline, 124.76 for draft length 2, and 101.12 for draft length 5. The larger
concurrency cases remain in progress at this checkpoint. Training argument
compatibility was checked against the installed TRL/Transformers APIs before
loading any RL policy; deprecated warmup/checkpoint arguments were corrected.

The completed 15-case batch sweep was audited against exact saved answers,
settings, model revisions, and source hashes. All cases fit the shared memory
settings. Codex exported the real-data plot and compact summary to
`benchmarks/rtx5070-batch-sweep/`. Two-token sampled speedup decreased from
1.465x at concurrency 1 to 1.111x at 32 while acceptance remained near 80%.
Five-token speculation was approximately break-even at the largest caps.
These are single-seed finite-queue measurements without repeated timing
intervals. GRPO and staleness CLI targets were then connected; all 107 CPU
tests passed before the five-step GPU training smoke. No outputs or timings
were fabricated. No teammate-owned modules, drivers, or packages changed.

The five-step BF16 3B LoRA training smoke completed with valid rewards,
changed adapter hashes, three nonzero-gradient steps, and 6.65 GiB peak
PyTorch allocations (6.91 GiB reserved). The 13.17-second steady median implied
about 22 minutes for 100 optimizer steps before answer/save variation. Codex
reported this estimate before starting the fresh full run. The smoke adapters
are kept separately; no smoke update initializes the full experiment.

The trained smoke adapter also passed a full-size CPU merge: all 434 model
tensors saved without LoRA wrappers, and sampled attention/MLP tensors changed
in BF16 relative to the original base. At full-run checkpoint 25, the trained
adapter hash changed while the frozen reference adapter still matched step
zero exactly. Optimizer and trainer states were present. The final export
also checks frozen-reference hashes and plots the trainer's rollout KL metric.

Full 3B BF16 LoRA GRPO completed all 100 optimizer steps in 1,486.1 seconds,
with 6.72 GiB peak PyTorch allocation, 7.18 GiB reserved, 98 nonzero-gradient
steps, and all five requested adapters. No fallback or quantization was used.
The untrained merged model was compared tensor by tensor with the original
base: 434 tensors and 3,085,938,688 stored elements matched exactly. CPU merges
of already-saved checkpoints were prepared during training with limited CPU
threads. GPU checkpoint timing starts only after the training process exits;
CPU merge preparation does not overlap those inference measurements.

The completed training reward/KL figures were inspected and exported with the
native training summary. Mean rollout reward was 0.865, mean rollout KL was
0.00413, 79% of prompt groups had zero reward variance, and 1.25% of completions
reached the output cap. These describe training rollouts, not held-out policy
improvement. No monotonic reward or acceptance trend is assumed in the report.

All ten held-out checkpoint arms completed. Codex's final export independently
recomputed every accuracy, checked prompt alignment and source/package
provenance, confirmed BF16 optimized execution and warmup exclusion, verified
all frozen-reference and draft hashes, and repeated the exact step-zero weight
comparison. No checkpoint or merged-model cleanup was needed (102.3 GiB free).
All measured checkpoint/combined figures were inspected. The completed report
and versioned JSON/plots are in `benchmarks/rtx5070-grpo/`.

Acceptance was 80.51%, 80.08%, 80.71%, 81.62%, and 81.20% at steps
0/25/50/75/100, while speedup stayed 1.48x-1.52x. This short KL-regularized LoRA
run did not produce draft staleness. The report treats noisy reward and
single-seed accuracy/timing differences cautiously; it does not claim absence
of staleness under arbitrary policy shifts or acceleration inside RL training.
Philip requested local commits and explicitly deferred pushing; no push was
performed. No teammate-owned data, reward, or metrics logic was modified.

### Policy Drift Follow-up

Under Philip's experimental brief, Codex reconciled the branch with the
quantized-draft contribution, ran the GSM8K training-row screen and GRPO
pilots, and completed BF16 LoRA training with checkpoint resume checks.
It measured full-vocabulary policy drift and teacher-forced draft agreement,
ran matched vLLM comparisons, and audited saved outputs and dataset alignment.
It documented the speculative AWQ startup failure and its effect on what
could be concluded about live adapter routing. The versioned study contains
the measured tables, figures, settings, and reproduction commands.

