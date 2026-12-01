# DSC180A-Project

## Overview

UCSD data science capstone studying speculative decoding for RL rollouts.
As an RL policy changes during training, a fixed draft model may become stale
and its acceptance rate may fall. The first milestone is to run speculative
decoding with vLLM on GSM8K and compare speed, acceptance, and accuracy with a
baseline, then benchmark saved GRPO policy checkpoints with a fixed draft.

- Initial benchmark target: `Qwen/Qwen2.5-1.5B-Instruct`.
- Validated acceleration target: `Qwen/Qwen2.5-3B-Instruct`.
- Draft: `Qwen/Qwen2.5-0.5B-Instruct` (shared tokenizer).
- Validated hardware: one RTX 5070, 12 GB VRAM, Blackwell SM120.
  Teammates develop on their own NVIDIA GPUs.

**Current status:** data loading, prompt formatting, numeric rewards, baseline
and speculative generation, timing, acceptance metric extraction, result
saving, plotting, and a greedy output comparison command are implemented.
Accuracy evaluation supports both baseline and speculative configs.
All 107 CPU tests and a real RTX 5070 vLLM smoke test pass. The GPU greedy
comparison passes with 0/3 differences in two consecutive batch-invariant runs.
The matched 20-prompt greedy and sampled GPU preflights passed. Clean full
200-prompt greedy generation and evaluation runs completed with 0/200
exact-string differences and 71.5% accuracy in both modes. Plots were generated
from real results. All four modes now have matched 200-prompt generation and
evaluation results, including sampling at temperature 1.0 and top_p 1.0.
A larger 3B target achieved 1.30x sampled throughput in a 20-question preflight
and 1.24x in the completed 200-question confirmation.
The matched 3B greedy comparison also completed: 1.59x throughput, 0/200
differing strings, and 83.5% accuracy in both modes.
The main sampled profile now uses optimized execution and probabilistic draft
proposals. The original five-token 200-question comparison measured 81.60 vs
101.34 tokens/sec (1.24x). A controlled draft-length sweep then selected two
tokens and confirmed 118.87 tokens/sec on 200 questions (1.46x baseline).
The earlier full results used batch invariance and greedy proposals.
A new 200-question concurrency sweep completed all 15 cases: two-token sampled
speedup fell from 1.465x at concurrency 1 to 1.111x at 32 while acceptance stayed
near 80%. The 3B BF16 LoRA GRPO five-step smoke and fresh 100-step run passed.
All five requested adapters and ten held-out checkpoint benchmarks completed.
Draft acceptance stayed at 80.08%-81.62% and sampled speedup at 1.48x-1.52x:
this short, regularized LoRA run did not produce the expected draft staleness.
The [completed study report](benchmarks/rtx5070-grpo/README.md) includes the
combined figure, exact tables, reproduction commands, and limits.

The follow-up trained a 1.5B policy for 400 steps and measured drift and draft
acceptance across nine checkpoints. See the [capstone results summary](RESULTS_SUMMARY.md)
and the [full policy drift study](benchmarks/rtx5070-grpo-drift/README.md).

The compact [benchmark summary](benchmarks/rtx5070-gsm8k/summary.json),
[draft-length sweep plot](benchmarks/rtx5070-gsm8k/draft-length-sweep-20.png),
and [recommended sampled comparison plot](benchmarks/rtx5070-gsm8k/sampling-comparison-200.png)
are tracked in Git for sharing. The summary includes the historical 1.5B/3B
comparisons, current 200-question results, 20-question sweep, settings, and
source hashes. Larger raw completion archives, logs, and caches remain local
under the ignored `results/` and `.cache/` paths.

| Owner | Files |
| --- | --- |
| Philip | `src/generate.py`, `src/check.py`, and their tests |
| Maggie | `src/metrics.py` |
| Chentao | `src/data.py`, `src/reward.py`, `tests/test_reward.py` |
| Chentao (selfspec/train_grpo), Philip (GPU runs) | `src/selfspec.py`, `src/train_grpo.py`, `tests/test_selfspec*.py` (self-speculative RL study) |

## Setup

Use Python 3.12 on the RTX 5070 machine. A virtual environment is recommended
so project packages do not affect other Python projects. Run these commands
from the repository root in a Linux or WSL2 terminal:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For WSL2, install Ubuntu and verify GPU access from the Ubuntu terminal:

```bash
nvidia-smi
```

WSL2 uses the Windows NVIDIA driver; do not install a separate Linux NVIDIA
driver inside the WSL2 distribution. Native Linux systems should use their
normal NVIDIA driver and CUDA setup.

The CPU-only setup is enough to run the tests and fake-data plot. Install the
test and plotting dependencies with:

```bash
python -m pip install pytest matplotlib
```

For GPU runs on native Linux or WSL2, install the pinned stack:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The pinned GPU stack is intended for Linux and WSL2. The `baseline`,
`specdec`, `eval`, and `check` targets require a compatible NVIDIA GPU with
sufficient VRAM, a working CUDA runtime, model downloads, and the pinned vLLM
stack. The measured RTX 5070 results are recorded below.

## Tested GPU setup

The GPU smoke test passed on November 23, 2026 with the following setup.
The original PyTorch/vLLM pins installed successfully. Compiler dependencies
were aligned with the CUDA 13.0 runtime; no GPU driver or system CUDA
installation was changed. The greedy check now passes with batch-invariant
execution enabled in both modes.

| Component | Tested value |
| --- | --- |
| Host | Windows 25H2, build 26200.9974 |
| WSL package / Linux kernel | 3.0.5 / 6.18.58.1-1 |
| Distribution | Ubuntu 24.04.5 LTS, WSL2 |
| GPU | NVIDIA GeForce RTX 5070, 12,227 MiB, compute capability 12.0 |
| Windows NVIDIA driver | 621.01; driver-reported CUDA support 13.5 |
| Python | 3.12.3 |
| vLLM | 0.32.0 |
| PyTorch | 2.13.0 (`torch.__version__`: `2.13.0+cu130`), CUDA runtime 13.0 |
| Venv CUDA compiler | NVCC / CRT / NVVM 13.0.88; CCCL 13.0.85 |
| Transformers / Datasets | 5.19.0 / 4.7.0 |

PyTorch reports `sm_120` among its compiled architectures. A CUDA matrix multiply
passed, and vLLM generated `Hello! How can I assist you today?` with
`Qwen/Qwen2.5-0.5B-Instruct`. All 75 CPU tests passed in this Linux environment.
`requirements-gpu-lock.txt` records the exact installed packages and is loaded
as constraints by `requirements.txt`. A final `pip check` passed, and all 218
installed package versions exactly matched that lock.

The validated Hugging Face model snapshots were
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` for the target and
`7ae557604adf67be50417f59c2c2f167def9a775` for the draft. The generated
`results/gpu-environment.json` also records these revisions, package versions,
the CUDA architecture list, driver output, and hashes of the selected questions.

From administrator PowerShell, install WSL and Ubuntu. If Windows requests a
reboot, restart and rerun the install command to finish adding the distribution:

```powershell
wsl --install -d Ubuntu-24.04 --no-launch
```

Install the Linux prerequisites from PowerShell (these commands use Ubuntu's
root account and do not require a Linux password):

```powershell
wsl -d Ubuntu-24.04 -u root -- apt-get update
wsl -d Ubuntu-24.04 -u root -- apt-get install -y python3.12-venv python3.12-dev build-essential libnuma1
wsl -d Ubuntu-24.04
```

In Ubuntu, use the repository root and a venv on the Linux filesystem. On the
validation machine the repository is `/mnt/c/Dev/Projects/DSC180A-Project` and
the venv is `/home/philip/venvs/dsc180a-gpu`:

```bash
cd /mnt/c/Dev/Projects/DSC180A-Project  # adjust for your checkout
python3.12 -m venv ~/venvs/dsc180a-gpu
source ~/venvs/dsc180a-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check

# Set venv compiler paths and WSL driver linking, without system CUDA changes.
source scripts/activate-gpu.sh

nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.get_arch_list())"
python run.py test
python run.py check
```

The `python3.12-dev` package is required: without its `Python.h`, Triton's
runtime C extension fails to compile during engine startup. Activate the venv
and source `scripts/activate-gpu.sh` in every new shell. Initial startup downloads
model weights and compiles/autotunes kernels; later starts reuse local caches.

An unconstrained install selected NVCC/CRT/NVVM 13.5.37 and CCCL 13.3.5.0.6
alongside PyTorch's CUDA 13.0 runtime headers. FlashInfer sampling JIT then
failed with `CUDA compiler and CUDA toolkit headers are incompatible` during
the greedy check's warmup. The explicit `cuda-toolkit[nvcc,cccl]==13.0.3.0`
requirement and matching compiler pins in the lock fix that mismatch entirely
inside the venv, following [NVIDIA's component versions](https://pypi.org/project/cuda-toolkit/13.0.3.0/).
The activation helper also supplies venv-local `lib64` and `libcudart.so`
symlinks expected by FlashInfer, and adds `/usr/lib/wsl/lib` to the compiler's
library search path. Without these paths its JIT linker reports missing
`-lcudart` and `-lcuda`. The FlashInfer sampling kernel was compiled and executed
successfully after these fixes.

The four original 1.5B benchmark configs retain 200 prompts and use
`gpu_memory_utilization=0.55`, `max_model_len=2048`, and `max_num_seqs=1`.
The shared limits leave VRAM for the Windows desktop and use the same context
and request concurrency in both modes. The standalone draft smoke test used
`gpu_memory_utilization=0.65` and eager execution. The activation helper now
defaults `VLLM_BATCH_INVARIANT=0` for vLLM's normal optimized benchmark execution.
The `check` target separately enables batch invariance for its strict greedy
comparison and restores the caller's environment afterward. In vLLM 0.32.0 on
this GPU, batch invariance selects consistent kernels, disables torch.compile,
and enables breakable CUDA graphs. Earlier measured tables explicitly used
`VLLM_BATCH_INVARIANT=1`; export that value before running their commands to
reproduce that execution profile. Exact greedy agreement is not guaranteed
with default kernels. Both arms of a performance comparison must use the same
execution profile; enabling default optimizations does not guarantee a larger
speculative speedup.
The earlier greedy preflight used a 0.7 memory budget. Fresh idle-GPU runs use
0.55 in every mode because the Windows desktop was consuming about 3.5 GB of
VRAM before model startup; the lower budget leaves more room for those allocations.

### GPU validation outcome

An initial default-kernel `python run.py check` reported 1/3 differing strings.
The original failed run did not preserve its completion strings. The diagnostic
capture added afterward reproduced 0/3 differences with unchanged settings;
both captured responses to `17 + 25` ended with 42. A token-probability trace
showed different target probabilities across the baseline and speculative
execution paths, including an exact top-choice tie at generated token index 24
between `:\n\n` and ` together` after the words `the two numbers`.

This is consistent with numerical sensitivity around a tied greedy choice; the
exact divergence in the original unretained output cannot be established.
[vLLM documents that default execution is not reproducible](https://docs.vllm.ai/en/v0.32.0/usage/reproducibility/).
The supported [batch-invariance setting](https://docs.vllm.ai/en/v0.32.0/features/batch_invariance/)
is enabled for both modes rather than weakening the exact-string comparison.
Two consecutive independent checks then reported:

```text
LLM.get_metrics() speculative names: vllm:spec_decode_num_accepted_tokens, vllm:spec_decode_num_accepted_tokens_per_pos, vllm:spec_decode_num_draft_tokens, vllm:spec_decode_num_drafts
Acceptance metrics: mean_acceptance_length=4.1, acceptance_rate=0.62
Greedy output comparison: 0/3 completions differ.
```

The three required counter names match `SPEC_COUNTERS`; no rename was needed.
These are genuine acceptance measurements from the three raw math prompts in
`config/check.json`, not GSM8K benchmark results. `check --outputs <path>` now
retains prompts and both exact completion strings, including failures. The
reports and benchmark output archives record `VLLM_BATCH_INVARIANT` explicitly.

## Data

Use the GSM8K test split for the initial benchmark. `load_gsm8k` selects a
reproducible sample and returns `{"question": str, "answer": str}` records, with
the final numeric answer extracted from the dataset's `#### <number>` line.
`format_prompt` applies the target tokenizer's chat template and instructs the
model to end with a numeric answer. The dataset is downloaded lazily when a
generation or evaluation target runs.

The greedy configs (`config/baseline.json`, `config/specdec.json`) default to
200 prompts, seed 0, temperature 0.0, and 512 maximum output tokens. The sampled
configs (`config/baseline_sample.json`, `config/specdec_sample.json`) retain the
same settings except for temperature 1.0 and top_p 1.0. Speculative decoding
defaults to 5 draft tokens. `top_p` defaults to 1.0 when absent from a config.
`draft_sample_method` is forwarded to vLLM when supplied. In the pinned vLLM
0.32.0, omitting it selects greedy draft proposals, even with a sampled target.
Set it to `"probabilistic"` to sample draft proposals and retain their full
probabilities for the standard acceptance-ratio and residual-correction rule.
Both proposal methods preserve the target sampling distribution in the
algorithm; they can differ in acceptance, memory use, and throughput. The
earlier sampled tables used greedy draft proposals, not probabilistic ones.

## Recommended sampled benchmark

The main sampling comparison uses the 3B target and 0.5B draft in BF16 with
vLLM's default optimized execution. Both arms sample at temperature 1.0 and
top_p 1.0; the speculative arm also samples its draft proposals using
`draft_sample_method="probabilistic"`. This follows the full-probability
proposal and correction algorithm, rather than vLLM's greedy-proposal default.
See [vLLM's proposal options](https://docs.vllm.ai/en/v0.32.0/api/vllm/config/speculative/#vllm.config.speculative.SpeculativeConfig.draft_sample_method).

The recommended draft length is now **2**, following the controlled sweep and
200-question confirmation below. Use
`config/experiments/specdec_sample_3b_optimized_k2.json` with the optimized
baseline; the commands at the end of the sweep section reproduce that pair.
The original five-token profile remains available as a measured reference.

The matched five-token reference configs are `config/experiments/baseline_sample_3b_optimized.json`
and `config/experiments/specdec_sample_3b_optimized.json`: 200 questions, seed 0,
512 output tokens, 2,048 context tokens, concurrency one, a 0.7 memory budget,
and five draft tokens for speculation. `enforce_eager=false` leaves compilation
and CUDA graph optimizations available. Existing configs and historical results
are retained; this profile writes to `results/target3b_sample_optimized/`.

To reproduce the five-token reference from the Ubuntu repo root with the GPU
venv activated:

```bash
export VLLM_BATCH_INVARIANT=0
source scripts/activate-gpu.sh
python run.py test
# check temporarily uses batch-invariant, greedy execution, separate from timings.
python run.py check --config config/experiments/specdec_sample_3b_optimized.json --outputs results/target3b_sample_optimized/greedy-check.json
# Each eval measures generation and scores that same set of completions once.
python run.py eval --config config/experiments/baseline_sample_3b_optimized.json --outputs results/target3b_sample_optimized/baseline-200.json
python run.py eval --config config/experiments/specdec_sample_3b_optimized.json --outputs results/target3b_sample_optimized/specdec-200.json
MPLBACKEND=Agg python -c 'from src.metrics import plot_comparison; plot_comparison("results/target3b_sample_optimized/results.json", "results/target3b_sample_optimized/comparison-200.png")'
```

Use copies with `n_prompts=20` for a preflight. The saved output archives record
the config, runtime batch-invariance flag, completions, accuracy, and timings.
The strict greedy check is a separate diagnostic; sampled strings can differ
between modes, and finite accuracy differences do not prove a distributional
change. This profile changes both proposal strategy and execution settings, so
comparison against the earlier tables does not isolate either change's effect.
The completed measurements for this profile are recorded below.

### Optimized sampled preflight (20 questions, five-token reference)

The five-token profile passed its strict greedy GPU check with 0/3 differing
strings, followed by matched sampled evaluations on 20 questions:

| Mode | Tokens/sec | Mean latency (s) | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optimized baseline | 79.00 | 2.355 | n/a | n/a | 75% (15/20) |
| Optimized specdec, sampled draft | 102.19 | 1.702 | 4.186 | 63.72% | 85% (17/20) |

The measured throughput ratio was 1.294x. Both timing runs recorded
`VLLM_BATCH_INVARIANT=0`, BF16 weights, and active torch.compile and CUDA graphs;
the correctness check separately recorded batch invariance enabled. Source and
config hashes, exact completions, rescored accuracy, prompt alignment, and
acceptance ranges were audited. The real-data plot was visually inspected.
`results/target3b_sample_optimized/summary-20.json` records the measurements;
the full confirmation follows. This small single-seed accuracy difference is
not evidence that speculation improves answer quality.

### Optimized sampled comparison (200 questions, five-token reference)

Both evaluations completed with the same 200 questions and seed, optimized
execution, BF16 models, and the limits listed above:

| Mode | Tokens/sec | Mean latency (s) | Mean output tokens | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Optimized baseline | 81.60 | 2.572 | 209.855 | n/a | n/a | 78.5% (157/200) |
| Optimized specdec, sampled draft | 101.34 | 2.051 | 207.845 | 4.242 | 64.85% | 77.0% (154/200) |

This is 1.242x output-token throughput (24.2% higher) and 20.2% lower mean
latency. Output lengths differ under sampling, so latency also reflects
different generated work. Relative throughput gain is similar to the earlier
batch-invariant, greedy-proposal 3B comparison (1.243x), while both arms now
deliver about twice that profile's absolute throughput. Execution and proposal
settings changed together; these results do not isolate the effect of either
change. The three-answer accuracy gap in one sample does not establish a
change in the target distribution or model quality. All 200 sampled strings
differed across modes, which is expected to be allowed under sampling.

Saved configs, source hashes, model revisions, matching questions and gold
answers, independently recomputed rewards, metric ranges, and the actual
runtime logs were checked. Both timing arms recorded `VLLM_BATCH_INVARIANT=0`,
`CompilationMode.VLLM_COMPILE`, CUDA graphs, BF16, and no quantization. One
answer-parser audit flag was inspected: question 151 correctly ended with
`$36 / 18 hours = #### 2`; the existing scorer credited the correct final 2.
No data, reward, or metrics code changes were needed.

Artifacts are in `results/target3b_sample_optimized/`: `baseline-200.json`,
`specdec-200.json`, `summary-200.json`, `environment.json`,
`source-manifest.json`, `answer-audit-200.json`, and the visually inspected
`comparison-200.png`. The plot uses a frozen input derived from the real
results history. Package pins and model revisions are unchanged from the
tested 3B setup. These remain fixed-policy inference measurements at
concurrency one. The later batch and GRPO sections below extend these controls.

### Sampled draft-length sweep

The controlled experiment varies only `num_speculative_tokens` over
1, 2, 3, 5, and 8 using the optimized BF16 3B/0.5B sampled profile. The existing
five-token profile is the reference; the added configs are
`config/experiments/specdec_sample_3b_optimized_k{1,2,3,8}.json`.
All retain 200 questions and the same seed, target/draft sampling, context,
output limit, concurrency, and memory budget. Each length writes to its own
results history under `results/target3b_sample_draft_length/k<length>/` so
the shared `specdec_sample` label cannot collapse different lengths in a plot.

First evaluate copies with `n_prompts=20` on the same questions as the saved
optimized baseline and length-5 preflight. Reuse those exact archived references
after checking config/source compatibility. Select by output-token throughput,
then confirm a clear improvement on 200 questions; do not choose a draft length
by its sampled accuracy on a small preflight. Acceptance rate alone is also
insufficient: a longer draft can accept more tokens per verification while
costing more draft time.

The 20-question sweep completed on `main`, after merging all GPU validation
commits. The source/config-matched archived baseline measured 79.00 tokens/sec
and 75% accuracy. Length 5 reuses its matched archived preflight; the other
lengths are fresh evaluations:

| Draft length | Tokens/sec | Speedup over baseline | Mean latency (s) | Mean acceptance length | Acceptance rate | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 103.41 | 1.309x | 1.625 | 1.843 | 84.34% | 80% |
| 2 | 114.92 | 1.455x | 1.600 | 2.603 | 80.15% | 90% |
| 3 | 104.03 | 1.317x | 1.651 | 3.145 | 71.51% | 80% |
| 5 (reference) | 102.19 | 1.294x | 1.702 | 4.186 | 63.72% | 85% |
| 8 | 84.32 | 1.067x | 2.157 | 5.325 | 54.06% | 85% |

Length 2 led by 12.5% over length 5, meeting the exploratory 5% improvement
screen for a full confirmation. It was selected by throughput, not its sampled
accuracy. It then passed the strict greedy check with 0/3 differing strings
and completed the 200-question confirmation below.
These are single-seed measurements with archived references, not fresh
interleaved repeats or proof of a global optimum. All saved scores, inputs,
runtime flags, metric ranges, and source/config compatibility were checked.
The one answer-audit flag was the already verified valid final answer 2 in
the archived length-5 response. No teammate-owned logic was changed.
`results/target3b_sample_draft_length/summary-20.json` records the table and
source provenance; `comparison-20.png` is the visually inspected real-data plot.

The completed 200-question confirmation compared against the same preserved
optimized baseline and length-5 archives:

| Mode | Tokens/sec | Speedup over baseline | Mean latency (s) | Mean output tokens | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (reference) | 81.60 | 1.000x | 2.572 | 209.855 | n/a | n/a | 78.5% (157/200) |
| Specdec, length 5 (reference) | 101.34 | 1.242x | 2.051 | 207.845 | 4.242 | 64.85% | 77.0% (154/200) |
| Specdec, length 2 | 118.87 | 1.457x | 1.787 | 212.425 | 2.603 | 80.14% | 80.0% (160/200) |

Length 2 delivered 17.3% more tokens/sec than length 5 and 45.7% more than
target-only decoding. Mean latency was 30.5% below baseline, with different
sampled output lengths as shown. This supports using two draft tokens for
the current model pair, hardware, and concurrency-one workload. It does not
establish a global optimum, statistical confidence from repeated timings,
or an accuracy gain. Baseline and length 5 are archived, source/config-matched
references rather than freshly interleaved repeats. All model, sampling,
memory, and execution settings stayed fixed; only draft length changed.

The completed archives were independently rescored and checked for identical
questions and gold answers, source/config hashes, finite timing values,
acceptance ranges, BF16 execution, active compilation and CUDA graphs, and
batch invariance off. There were no new answer-audit flags in the length-2
outputs; the only flag across the comparison was the valid archived length-5
answer already inspected above. No data, reward, or metrics logic changed.

`results/target3b_sample_draft_length/summary-200.json` records the audited
comparison. The new raw archive is `k2/eval-200.json`, and its greedy check is
`k2/greedy-check.json`. Both `comparison-20.png` and `comparison-200.png` were
generated from real saved results and visually inspected. Source compatibility
checks account for config line endings changed by the Windows fast-forward;
there were no computational changes to the reused reference setup.

To reproduce the recommended pair from the GPU environment, reuse a matching
baseline archive if available; otherwise run the baseline command once:

```bash
export VLLM_BATCH_INVARIANT=0
source scripts/activate-gpu.sh
python run.py check --config config/experiments/specdec_sample_3b_optimized_k2.json --outputs results/target3b_sample_draft_length/k2/greedy-check.json
python run.py eval --config config/experiments/baseline_sample_3b_optimized.json --outputs results/target3b_sample_optimized/baseline-200.json
python run.py eval --config config/experiments/specdec_sample_3b_optimized_k2.json --outputs results/target3b_sample_draft_length/k2/eval-200.json
MPLBACKEND=Agg python - <<'PY'
import json
from pathlib import Path
from src.metrics import plot_comparison
output = Path('results/target3b_sample_draft_length')
paths = (Path('results/target3b_sample_optimized/baseline-200.json'),
         output / 'k2/eval-200.json')
rows = [json.loads(path.read_text())['stats'] for path in paths]
rows[1] = dict(rows[1], config='specdec_sample_k2')
plot_input = output / 'recommended-plot-input-200.json'
plot_input.write_text(json.dumps(rows, indent=2))
plot_comparison(str(plot_input), str(output / 'recommended-comparison-200.png'))
PY
```

## Batch-concurrency sweep

`python run.py sweep` uses `config/sweep.json` to compare maximum sequence
concurrency 1, 4, 8, 16, and 32 with baseline and sampled drafts of length 2
and 5. It uses the 3B/0.5B BF16 pair, temperature 1, top_p 1, optimized
execution, 200 fixed GSM8K test questions, seed 0, and 512 output tokens.
The shared starting resource limits are a 2,048-token context, 0.7 GPU memory
budget, and 2,048 scheduled tokens per iteration. The longest formatted prompt
plus 512 output tokens is checked before any GPU run.
An initial 1,024-token context with a 2,048-token scheduling budget triggered
an illegal memory access in compiled SiLU during vLLM's engine autotune/warmup.
The same speculative probe passed after restoring the previously validated
2,048-token context. The failed diagnostic logs are retained separately; this
does not establish a general limitation of shorter contexts. No driver or
system CUDA changes were made.

`batch_size` defaults to 1, preserving one blocking call per prompt. Values
above 1 set `max_num_seqs=batch_size` and submit the entire prompt set to one
`LLM.generate` call. This measures continuous batching with a concurrency cap,
including the final draining requests, rather than equally sized static chunks.
Each sweep arm first warms the engine on one synthetic request per concurrent
sequence, up to 64 tokens, clears the prefix cache, then snapshots acceptance
counters. Warmup time/tokens are excluded. Historical configs still default to
no separate benchmark warmup, so their timings remain a separate profile.

Results record `batch_size`, total measured `wall_time_s`, `generated_tokens`,
and the label (`baseline_bs16`, `specdec_g2_bs16`, etc.). For batched calls,
`mean_latency_s` is amortized wall time per prompt; it is not mean response
latency. `latency_kind` makes that distinction explicit. Where vLLM provides
arrival/finish timestamps, `mean_request_latency_s` separately includes the
queueing delay of submitting all prompts at once.

Each run writes its config, exact answers, log, and metrics independently under
`results/batch_sweep/<label>/`. Completed archives are validated and reused on
resume; changed source/settings require a fresh output directory. Actual GPU
memory failures are reported as skipped cases; other failures abort with all
completed archives retained. `summary.json` records matching baseline ratios,
and `comparison.png` plots throughput and speedup versus concurrency with a
dashed 1.0x reference. The CPU tests cover batching, warmup exclusion,
failure isolation, resume validation, and matched comparison arithmetic.

The restored-context GPU preflight passed with eight questions at concurrency
4 and 32, for baseline and both draft lengths. Its 32-request synthetic warmup
also completed. No memory skips were needed. Because only eight measured
questions were queued, this is a functional/resource check rather than the
final scaling measurement; the full sweep queues 200. Prepared GRPO reward,
checkpoint, and merge-path contracts plus CLI dispatch bring the suite to
107 passing tests.

All 15 full cases completed without memory skips. The longest input was 192
tokens (704 including the output allowance). These fresh controls use explicit
warmup and should not be substituted into historical unwarmed tables.

| Concurrency | Draft length | Baseline tok/s | Specdec tok/s | Speedup | Acceptance length | Acceptance rate |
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

![Measured sampled concurrency sweep](benchmarks/rtx5070-batch-sweep/comparison.png)

The [versioned summary](benchmarks/rtx5070-batch-sweep/summary.json) includes
all scores, source/package provenance, model revisions, and archive hashes.
Two-token speculation remains faster at every tested cap, but its relative
gain shrinks from 46.5% to 11.1%. Acceptance stays approximately constant.
Five-token drafting is around break-even at the largest caps. These are
single-seed finite-queue measurements without repeated-timing confidence
intervals. This queues distinct questions, rather than GRPO prompt groups.

## GRPO and fixed-draft checkpoint evaluation

`train_grpo` uses `config/grpo.json`: the pinned 3B policy in BF16, rank-16
LoRA on attention and MLP projections, four sampled generations per prompt,
512 completion tokens, learning rate 2e-5, and 100 optimizer steps. Only the
adapter is trained. The train split and existing correctness reward are used;
speculative decoding is used only in later evaluation. Adapters at steps 0,
25, 50, 75, and 100, optimizer states, rewards, and memory/timing summaries
are saved in ignored local checkpoint/results directories.

Generation uses Transformers with KV caching. TRL's colocated vLLM creates a
second BF16 policy copy; two 3B copies plus caches and training state exceed
this GPU's usable memory. This retains the 3B model without quantization.
The separate five-step smoke config cannot overwrite the full run.

`staleness` merges each adapter on CPU into its original pinned base, then
evaluates baseline and sampled speculation on 100 fixed test questions with
the unchanged 0.5B draft and two proposal tokens. It records matched speedup,
acceptance, and accuracy, and checks draft weight hashes before/after.
Merge directories are ignored, constrained to `models/`, and only completed
merges can be reclaimed if disk space is tight. Reward and checkpoint curves
are saved beside the JSON summaries. The five-step training smoke passed
before full training; a full-size trained-adapter CPU merge also passed.

The real five-step 3B smoke passed: 93.1 seconds including save overhead,
13.17-second steady median steps, peak PyTorch allocation 6.65 GiB and reserve
6.91 GiB. Three steps had nonzero gradients and the final adapter hash differs
from step zero. The initial 100-step estimate is about 22 minutes of step time,
with answer-length and checkpoint overhead variation. No fallback or
quantization was needed. The completed full-run measurements follow.

The fresh full run completed all 100 steps in **1,486.1 seconds (24m46s)**,
with a 13.68-second steady median. Peak PyTorch allocation was **6.72 GiB**
(7.18 GiB reserved); 98 steps had nonzero gradients. Checkpoints 0, 25, 50,
75, and 100 are saved with the trained adapter and frozen reference; nonzero
steps also have optimizer/trainer state. The final adapter hash differs from
step zero. Every stored tensor in the merged step-zero model was checked
against the original base: all 434 tensors matched exactly.

The measured [training summary](benchmarks/rtx5070-grpo/training-summary.json),
[reward curve](benchmarks/rtx5070-grpo/reward.png), and
[rollout KL curve](benchmarks/rtx5070-grpo/policy-drift.png) are versioned.
Mean rollout reward was 0.865; 79% of prompt groups had identical rewards, and
1.25% of completions reached the length cap. Mean rollout KL was 0.00413
(0.00714 over the final ten steps). Changing prompt difficulty and sparse
within-group reward variation limit what the training reward curve establishes.
Held-out checkpoint accuracy is evaluated separately.

All five checkpoints completed baseline and speculative evaluation on the
same 100 test questions, with no training/test question overlap. Both the
fixed draft weights and frozen training reference were hash-verified unchanged.

| Step | Baseline tok/s | Specdec tok/s | Speedup | Acceptance length | Acceptance rate | Accuracy baseline / specdec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 84.65 | 125.35 | 1.481x | 2.610 | 80.51% | 78% / 84% |
| 25 | 84.66 | 128.06 | 1.513x | 2.602 | 80.08% | 80% / 86% |
| 50 | 84.53 | 127.61 | 1.510x | 2.614 | 80.71% | 79% / 85% |
| 75 | 84.49 | 128.62 | 1.522x | 2.632 | 81.62% | 83% / 82% |
| 100 | 84.67 | 128.90 | 1.522x | 2.624 | 81.20% | 80% / 79% |

Acceptance length includes the correction/bonus token. The observed result is
stable draft compatibility under this short run, with a 0.69 percentage-point
acceptance increase from step 0 to 100. It does not establish that fixed drafts
remain compatible after arbitrary policy shifts. One seed and one answer per
test question do not establish small accuracy or timing improvements. The
training subset contains 1,024 questions, but 100 steps use only 100 prompt
groups, four rollouts each. No speculative decoding ran inside training.

![Completed batch and GRPO study](benchmarks/rtx5070-grpo/study-overview.png)

The [full audited summary](benchmarks/rtx5070-grpo/summary.json) preserves
per-run stats, per-step rewards, source/package provenance, and weight/archive
hashes. `scripts/export-grpo-results.py` checks the local raw archives and
recreates these versioned figures. All models/adapters were retained with
102.3 GiB disk space free after evaluation; no cleanup was needed.

```bash
python run.py train_grpo --config config/grpo_smoke.json
python run.py staleness --config config/staleness_smoke.json
python run.py train_grpo
python run.py staleness
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/export-grpo-results.py
```

## Running each target

```bash
python run.py             # print usage
python run.py baseline    # baseline config: load, format, generate, save
python run.py specdec     # speculative config: load, format, generate, save
python run.py baseline_sample  # sampled baseline: temperature 1, top_p 1
python run.py specdec_sample   # sampled speculative: temperature 1, top_p 1
python run.py eval        # baseline config: generate, score rewards, save accuracy
python run.py eval --config config/specdec.json  # speculative accuracy
python run.py eval_sample # generate and score both sampled modes sequentially
python run.py plot        # results/results.json -> comparison.png
python run.py test        # run pytest with the current Python interpreter
python run.py check       # compare greedy baseline/specdec outputs on a GPU
python run.py train       # GRPO + LoRA on GSM8K train, saving adapter checkpoints
python run.py draftcost   # time target and candidate drafts in vLLM -> cost ratio c
python run.py acceptance  # draft acceptance vs. GRPO step for each draft variant
python run.py sweep       # sampled baseline/specdec throughput vs concurrency
python run.py train_grpo  # BF16 LoRA GRPO; saves adapters and reward curve
python run.py staleness   # fixed-draft benchmark of saved policy checkpoints
```

The `train`, `draftcost`, and `acceptance` targets belong to the self-speculative RL study described in
[Quantized self-speculative draft](#quantized-self-speculative-draft-for-lora-rl).

Use `--config <path>` with a generation target, `eval`, or `check` to select
a config copy without changing the originals. Use `--outputs <path>` with
generation or evaluation to save questions, gold answers, exact completions,
the config, and run statistics for inspection.
With `check`, `--outputs` instead saves the exact baseline/speculative comparison.
For `eval_sample`, use `--baseline-config` and `--specdec-config` to select a
matched pair of config copies. Its `--outputs` file contains both complete run
archives under `runs.baseline_sample` and `runs.specdec_sample`.

`baseline`, `specdec`, and `eval` require the full dependencies, a model
download, and a working GPU runtime. They load GSM8K, format prompts, run
generation, and append metrics to `results/results.json`. `eval` also scores
the completions with the numeric reward function. `test` runs the CPU test
suite, including mocked generation/check tests and reward/data tests; it does
not validate real model behavior.

`check` reads the math prompts in `config/check.json` directly, independently
of the GSM8K loading and prompt-formatting pipeline. It reads model settings
from `config/specdec.json`, forces temperature 0, and compares exact
completion strings on a small prompt set. It uses one child process at a time
so baseline GPU memory is released before speculative generation starts. It
prints `Greedy output comparison: X/N completions differ.` and exits nonzero
on a mismatch or failed run. This checks agreement between the two decoding
configurations; mathematical correctness is evaluated through the answer
scoring pipeline. This command requires a working vLLM GPU installation.
`check` stays greedy-only because sampled runs need not produce identical strings, even with the same seed.

### Sampled benchmarks

This suite uses temperature 1.0 and top_p 1.0 as an explicit sampled workload;
those settings are experiment choices rather than universal RL requirements.
vLLM supports stochastic draft-model speculative decoding (see its
[draft-model example](https://docs.vllm.ai/en/v0.32.0/features/speculative_decoding/draft_model/)).
The effect of sampling on speedup is measured rather than assumed.

`baseline_sample` and `specdec_sample` generate and save timing/acceptance
records. `eval_sample` regenerates and scores both modes with `reward()`, using
one child process at a time so each GPU engine releases its memory before the
next starts. Its configs must match except for draft-model settings; it uses
the same questions, seed, sampling settings, and limits for both modes.

Saved labels distinguish the workloads:

| Temperature | No draft model | With draft model |
| --- | --- | --- |
| 0 | `baseline` | `specdec` |
| Positive | `baseline_sample` | `specdec_sample` |

The existing plot groups by these labels and therefore keeps all four modes
separate. Sampled target overrides require a positive temperature. Baseline
acceptance metrics stay `null`, and generation-only targets leave accuracy
`null` until evaluation. `eval_sample` appends two accuracy records to the
configured results file and does not require the measured accuracies to match:
finite samples can differ by chance. A single 20-question run cannot establish
distributional equivalence or an accuracy difference. This remains one sampled
completion per question at concurrency one, without an RL training loop.

For a 20-prompt sampled preflight, create config copies and run the following
only when the GPU is idle:

```bash
mkdir -p .cache/gpu-validation
python - <<'PY'
import json
from pathlib import Path
for mode in ('baseline_sample', 'specdec_sample'):
    config = json.loads(Path(f'config/{mode}.json').read_text())
    config['n_prompts'] = 20
    Path(f'.cache/gpu-validation/{mode}-20.json').write_text(json.dumps(config, indent=2))
PY
python run.py baseline_sample --config .cache/gpu-validation/baseline_sample-20.json --outputs results/small-baseline-sample.json
python run.py specdec_sample --config .cache/gpu-validation/specdec_sample-20.json --outputs results/small-specdec-sample.json
python run.py eval_sample --baseline-config .cache/gpu-validation/baseline_sample-20.json --specdec-config .cache/gpu-validation/specdec_sample-20.json --outputs results/small-sampled-eval.json
```

Generation currently sends one prompt at a time. Each request's wall time
includes tokenization, prefill, decoding, and output handling. Model startup and
metric reads are excluded; there is no extra warmup, so first-call overhead is
included. `tokens_per_sec` is total generated tokens / summed request time and
`mean_latency_s` is the mean of those request times. This measures concurrency
one, not batched RL rollout throughput.

Acceptance uses before/after deltas from `LLM.get_metrics()` with stats enabled.
The runtime prints its vLLM version and observed speculative metric names.
The [official reader](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/metrics/reader.py)
returns counters without the Prometheus `_total` suffix:

- `vllm:spec_decode_num_drafts`
- `vllm:spec_decode_num_draft_tokens`
- `vllm:spec_decode_num_accepted_tokens`

Following [vLLM's formulas](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/spec_decode/metrics.py),
mean acceptance length is `1 + accepted / drafts` (including the bonus token),
and acceptance rate is `accepted / draft_tokens` as a fraction. Missing metrics
or zero denominators produce `null`. The installed vLLM 0.32.0 API was validated
on the RTX 5070: counters were available and acceptance values were numeric.
The observed mismatch count and exact environment are recorded in the tested
GPU setup above.

## Quantized self-speculative draft for LoRA RL

### Design

During RL the policy is trained with LoRA: policy = `W + BA`, where `W` is the
frozen bf16 base and `BA` the adapter. Instead of a separate small draft, the
draft is a **frozen 4-bit copy of the same base that reuses the live policy
adapter**: draft = `Q(W) + BA`. The draft follows every policy update for free,
so draft/target mismatch comes only from quantization error rather than
growing with training (staleness). Rejection sampling keeps rollouts exactly
on-policy whatever the draft is; the draft only affects speed.

Whether this is faster depends on two numbers, measured separately:

- **Acceptance `alpha`** (property of the two distributions) - measured by
  `run.py acceptance` with teacher forcing, no speculative kernels needed.
- **Draft cost ratio `c`** (draft time per token / target time per token) -
  measured by `run.py draftcost` on real vLLM 4-bit kernels.

With `k` draft tokens the predicted speedup is
`[(1 - alpha^(k+1)) / (1 - alpha)] / (k*c + 1)` (`src/selfspec.expected_speedup`).
A same-architecture 4-bit 1.5B draft keeps all 28 layers and the full LM head,
so `c` is not 0.25; expect small `k` to be best. The draft also needs its own
target-shaped KV cache (about 28 KB/token vs. 12 KB/token for the 0.5B draft),
which reduces the batch size that fits in 12 GB.

### Workflow

```bash
python run.py train        # config/train_grpo.json -> checkpoints/grpo/checkpoint-<step>
python run.py draftcost    # config/selfspec_cost.json -> results/selfspec/draft_cost.json
python run.py acceptance   # config/selfspec_acceptance.json -> results/selfspec/acceptance.{json,png}
# End-to-end self-speculative serving of one trained policy:
python run.py check --config config/selfspec_sample.json   # must report 0 differences
python run.py eval_sample --baseline-config config/selfspec_baseline_sample.json \
    --specdec-config config/selfspec_sample.json
```

1. **`train`** (`src/train_grpo.py`): TRL `GRPOTrainer` with a rank-16 LoRA on
   all attention/MLP projections, the shared numeric reward, and the GSM8K
   *train* split (evaluation always uses *test*). An adapter checkpoint is
   saved every `grpo.save_steps` steps. Lower `per_device_train_batch_size` or
   `max_completion_length` if 12 GB runs out; TRL's `use_vllm` options can
   speed up generation if memory allows.
2. **`draftcost`**: runs the target (with the policy adapter) and each candidate
   draft as standalone `baseline` runs in separate child processes, then saves
   `c = target tokens/sec / draft tokens/sec`. Drafts with `use_lora` serve the
   same adapter. Candidates use real 4-bit checkpoints (`Qwen2.5-1.5B-Instruct-AWQ`,
   `-GPTQ-Int4`), which vLLM runs with Marlin kernels; bitsandbytes NF4 is too
   slow to be a useful draft. Request times include prefill, so `c` is an
   end-to-end approximation at concurrency one.
3. **`acceptance`** (`src/selfspec.py`): for every saved policy checkpoint
   (plus step 0, the untrained model), sample rollouts from the policy on
   held-out questions, record policy accuracy, and teacher-force the rollouts
   through each draft variant. Per token it records `sum_x min(p, q)` for
   probabilistic proposals (or `p(argmax q)` with `"draft_sampling": "greedy"`;
   argmax agreement at temperature 0), plus a sequence-bootstrap 95% CI. When
   `draft_cost.json` exists, variants with a `cost_key` also get predicted
   speedups for each `k`.

### Draft variants (ablation)

| Variant | Draft | What it isolates |
| --- | --- | --- |
| `rtn4_live_lora` | 4-bit base + live policy LoRA | **the proposal**: quantization error only |
| `rtn4_no_lora` | 4-bit base, no adapter | quantization error + full staleness |
| `rtn4_refresh_every_100` | 4-bit base + adapter synced every 100 steps | staleness vs. sync interval |
| `rtn8_live_lora` | 8-bit base + live LoRA | bit-width vs. acceptance |
| `nf4_live_lora` | bitsandbytes NF4 base + live LoRA (QLoRA-style) | a second 4-bit scheme |
| `qwen0.5b_fixed` | separate 0.5B model (current setup) | baseline: model gap + staleness |

The gap between `rtn4_live_lora` and `rtn4_no_lora` as the step increases
measures how much staleness costs, and whether sharing the adapter removes it.
`rtnN` variants simulate round-to-nearest group-wise quantization (group size
128, `lm_head` and embeddings left in bf16) by quantizing and then storing
dequantized bf16 weights: acceptance matches a real RTN kernel, while speed
does not, which is why `c` comes from vLLM's AWQ/GPTQ kernels instead. AWQ is
calibrated, so its acceptance should be at least as good as RTN-4.

### Validation status and open questions

- CPU tests cover quantization, acceptance math, checkpoint and refresh logic,
  config consistency, and target dispatch; a tiny randomly initialized Qwen2
  model with a PEFT adapter gave the expected ordering (8-bit > 4-bit > 3-bit;
  removing the adapter lowers acceptance). No GPU run of this study has been
  done yet.
- **vLLM draft LoRA:** `lora_adapter` makes vLLM serve the target as the LoRA
  policy. Whether vLLM 0.32.0 also applies the adapter inside the draft model
  is not confirmed, and LoRA + speculative decoding has had correctness bugs
  upstream. Before trusting `selfspec_sample` timings, `check` must report
  0/N differences with the adapter enabled, and the vLLM `acceptance_rate`
  should be close to the `rtn4_live_lora` (not `rtn4_no_lora`) prediction. If
  the draft ignores the adapter, the fallback is to merge the adapter and
  requantize the draft at each sync (draft becomes `Q(W + BA)` refreshed every
  N steps, measured by the `refresh_every` variant).
- The AWQ checkpoint stores fp16 scales while the target runs bf16; confirm
  that vLLM accepts the pair on SM120.

## Results

### Idle-GPU full greedy and sampled comparison (200 prompts)

All four original 200-prompt configs completed on the same questions with the
shared 0.55 memory budget and `VLLM_BATCH_INVARIANT=1`, with Valorant closed.
The final evaluation records in `results/results.json` were:

| Mode | Temperature | Tokens/sec | Mean latency (s) | Mean output tokens | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0 | 65.80 | 3.001 | 197.470 | n/a | n/a | 71.5% (143/200) |
| `specdec` | 0 | 73.45 | 2.689 | 197.470 | 4.701 | 74.02% | 71.5% (143/200) |
| `baseline_sample` | 1 | 69.43 | 2.550 | 177.035 | n/a | n/a | 57% (114/200) |
| `specdec_sample` | 1 | 56.51 | 3.036 | 171.580 | 3.610 | 52.20% | 52.5% (105/200) |

All 200 greedy completion strings matched exactly between baseline and
speculative modes. Every mode's evaluation rerun reproduced its generation-only
outputs exactly. Greedy speculation achieved 1.12x throughput, with 10.4% lower
mean latency. Sampled speculation achieved 0.81x throughput (18.6% lower), with
19.1% higher mean latency. Sampled output lengths differed, so latency also
reflects different amounts of generated work. These are single-seed,
concurrency-one measurements using the reproducible kernel setting above.

The separate greedy generation-only runs measured 65.36 and 73.76 tokens/sec
(1.13x), respectively. Sampled generation-only runs measured 70.31 and 56.85
tokens/sec (0.81x), with the same accuracy scores as the evaluation reruns.

Accuracy was recomputed from every archived completion with `reward()`.
Prompt/gold alignment, runtime settings, acceptance ranges, and correspondence
with the latest 200-prompt result records passed the final four-mode audit,
saved as `results/idle-full-all-modes-summary.json`. The earlier greedy-only
audit remains in `results/idle-full-summary.json`. The greedy archives are
`results/idle-baseline-200.json`, `results/idle-specdec-200.json`,
`results/idle-eval-baseline-200.json`, and `results/idle-eval-specdec-200.json`.
No teammate-owned data, reward, or metrics logic was changed.

Reproduce the full greedy suite from the activated Ubuntu GPU environment:

```bash
python run.py baseline --outputs results/idle-baseline-200.json
python run.py specdec --outputs results/idle-specdec-200.json
python run.py eval --outputs results/idle-eval-baseline-200.json
python run.py eval --config config/specdec.json --outputs results/idle-eval-specdec-200.json
MPLBACKEND=Agg python run.py plot
```

### Full sampled GPU suite (200 prompts)

Both sampled generation runs completed on the same 200 questions as the greedy
runs. They retain temperature 1.0, top_p 1.0, seed 0, the 512-token output limit,
2,048-token context, 0.55 memory budget, and batch-invariant execution. Both
accuracy evaluation reruns also completed; their final measurements appear
in the four-mode table above. Run the suite from the activated Ubuntu GPU
environment:

```bash
python run.py baseline_sample --outputs results/idle-baseline-sample-200.json
python run.py specdec_sample --outputs results/idle-specdec-sample-200.json
python run.py eval_sample --outputs results/idle-eval-sample-200.json
```

The evaluation runs both sampled modes sequentially and records accuracy in
`results/results.json`; its output archive retains both complete sets of
responses. All 200 sampled strings differed between baseline and speculative
modes, which is allowed under sampling. Within each mode, generation and
evaluation strings matched exactly. There were 80 questions both modes got
right, 34 only the baseline got right, 25 only speculation got right, and 61
both got wrong. The observed nine-answer accuracy gap comes from one seed and
does not establish a distributional change.

Numeric sanity checks flagged two credited baseline responses; inspection
confirmed both were valid (a spaced decimal `88. 00` and a boxed `200` followed
by a reference to five days). No credited speculative response was flagged.
The full audit confirmed prompt/gold alignment and identical shared settings
across all four modes. Package versions, model revisions, GPU capability, and
dataset hashes matched the earlier tested environment; its snapshot is retained
as `results/gpu-environment-before-sampled-200.json`.

### Validated 3B greedy and sampled acceleration profiles

To test whether a larger target makes the draft cost easier to amortize,
`config/experiments/baseline_sample_3b.json` and
`config/experiments/specdec_sample_3b.json` use
`Qwen/Qwen2.5-3B-Instruct` with the existing 0.5B draft. The initial preflight
used 20 questions, temperature 1.0, top_p 1.0, seed 0, five draft tokens,
512 maximum output tokens, and the same 2,048-token context and concurrency one.
Both modes use a 0.70 GPU memory budget and `VLLM_BATCH_INVARIANT=1`.

The new pair loaded successfully on the RTX 5070: vLLM reported 6.73 GiB of
model memory and 1.31 GiB available for KV cache. Its greedy correctness gate
passed with 0/3 differing strings. The full 200-question confirmation completed:

| Mode | Tokens/sec | Mean latency (s) | Mean output tokens | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B greedy baseline | 39.71 | 5.415 | 215.045 | n/a | n/a | 83.5% (167/200) |
| 3B greedy specdec | 63.21 | 3.402 | 215.045 | 4.613 | 72.26% | 83.5% (167/200) |
| 3B sampled baseline | 39.97 | 5.224 | 208.810 | n/a | n/a | 80% (160/200) |
| 3B sampled specdec | 49.69 | 4.332 | 215.290 | 3.659 | 53.19% | 83% (166/200) |

Greedy speculation achieved 1.59x throughput (59.2% higher) and 37.2% lower
mean latency. All 200 greedy completion strings matched exactly, with identical
output lengths and accuracy. Sampled speculation achieved 1.24x throughput
(24.3% higher) and 17.1% lower mean latency. Its mean output was longer,
so the latency comparison also includes different amounts of generated work.
The six-answer accuracy gap is a single-seed observation, not evidence of a
quality improvement from speculation.

For comparison, the 1.5B sampled pair achieved 0.81x throughput with 52.20%
acceptance. The 3B pair achieved a speedup with a similar 53.19% acceptance
rate. This is consistent with the draft becoming less expensive relative to
the target, although no profiler breakdown has isolated that cause. Absolute
speed and output quality also change when switching target models. The two
model pairs use their own matched baselines and different memory budgets:
0.55 for the 1.5B target and 0.70 for the 3B target.

Both targets' completed 200-question comparisons were:

| Target / draft | Greedy throughput ratio | Sampled throughput ratio |
| --- | ---: | ---: |
| 1.5B / 0.5B | 1.12x | 0.81x |
| 3B / 0.5B | 1.59x | 1.24x |

Every ratio compares speculation with the baseline for the same target and
temperature. These are fixed-weight, single-seed, concurrency-one measurements
with batch-invariant execution, rather than end-to-end RL training timings.

The earlier 20-question preflight measured:

| Mode | Tokens/sec | Mean latency (s) | Mean output tokens | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B sampled baseline | 39.78 | 4.962 | 197.4 | n/a | n/a | 65% (13/20) |
| 3B sampled specdec | 51.58 | 3.358 | 173.2 | 3.587 | 51.74% | 80% (16/20) |

The preflight throughput ratio was 1.30x. Its small sampled accuracy difference
does not establish a quality improvement. The committed experiment profiles
use 200 questions for the full comparison.
Both sizes write separate result histories: the 3B pair uses
`results/target3b_sample/results.json`. Reproduce the 20-question preflight from
the activated GPU shell using copies:

```bash
mkdir -p .cache/gpu-validation
python - <<'PY'
import json
from pathlib import Path
for mode in ('baseline', 'specdec'):
    config = json.loads(Path(f'config/experiments/{mode}_sample_3b.json').read_text())
    config['n_prompts'] = 20
    Path(f'.cache/gpu-validation/{mode}_sample_3b-20.json').write_text(json.dumps(config, indent=2))
PY
python run.py check --config config/experiments/specdec_sample_3b.json --outputs results/target3b_sample/greedy-check.json
python run.py eval --config .cache/gpu-validation/baseline_sample_3b-20.json --outputs results/target3b_sample/baseline-20.json
python run.py eval --config .cache/gpu-validation/specdec_sample_3b-20.json --outputs results/target3b_sample/specdec-20.json
```

The full confirmation uses the committed 200-question profiles. Run the two
modes separately to retain each completion archive even if a later run fails:

```bash
python run.py eval --config config/experiments/baseline_sample_3b.json --outputs results/target3b_sample/baseline-200.json
python run.py eval --config config/experiments/specdec_sample_3b.json --outputs results/target3b_sample/specdec-200.json
```

The greedy counterparts, `config/experiments/baseline_3b.json` and
`config/experiments/specdec_3b.json`, use the same 200 questions, model pair,
seed, context, output limit, memory budget, and batch-invariant setting, with
temperature 0. Both full greedy runs completed, and their measurements appear
in the four-mode table above. These modes write to a separate history at
`results/target3b_greedy/results.json`:

```bash
python run.py eval --config config/experiments/baseline_3b.json --outputs results/target3b_greedy/baseline-200.json
python run.py eval --config config/experiments/specdec_3b.json --outputs results/target3b_greedy/specdec-200.json
```

The final audit recomputed accuracy from all saved answers, verified alignment
with the original 200 GSM8K questions, checked shared configs and metric ranges,
and matched the latest completed history rows to their output archives. The
two numeric sanity-check flags were valid marked final answers on inspection;
the greedy numeric sanity check flagged no credited answers. No teammate-owned
reward logic was changed. All 200 sampled strings differed
between modes, which is allowed. A historical interrupted baseline entry remains
in the append-only history; the table and plots use the latest completed pair.

`results/target3b_sample/summary-200.json` stores the audited measurements and
source hashes. `baseline-200.json` and `specdec-200.json` retain each mode's full
answers; `eval-200.json` combines those archives. Source/config checksums for
checkpoint `c9c3cac` are in `source-manifest.json`. The environment snapshot
records the 3B model revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` and the
unchanged package versions. Results are saved in the main project folder.

`results/target3b/summary-200.json` combines the four audited 3B records, their
throughput ratios, the 0/200 greedy mismatch count, and hashes of the two
histories and output archives. The greedy source/config snapshot is retained
at `results/target3b_greedy/source-manifest.json` for checkpoint `bfbcff4`.
Package versions and both model revisions matched the sampled run's environment.

The visually checked `results/target3b_sample/comparison-200.png` shows the 3B
pair, and `results/target3b_sample/speedup-by-target.png` compares the measured
sampling speedup for each target against its own baseline. Both use real
benchmark records. To plot the 3B profile's own result history:

```bash
MPLBACKEND=Agg python -c "from src.metrics import plot_comparison; plot_comparison('results/target3b_sample/results.json', 'results/target3b_sample/comparison-200.png')"
```

The complete four-mode figure is `results/target3b/comparison-200.png`.
`results/target3b/speedup-by-target-and-mode.png` compares greedy and sampled
speedups for both target sizes. These figures were visually inspected. To
recreate the four-mode input and plot from the real 3B histories:

```bash
MPLBACKEND=Agg python - <<'PY'
import json
from pathlib import Path
from src.metrics import plot_comparison
latest = {}
for folder in ('target3b_greedy', 'target3b_sample'):
    for record in json.loads(Path(f'results/{folder}/results.json').read_text()):
        if record['n_prompts'] == 200:
            latest[record['config']] = record
labels = ('baseline', 'specdec', 'baseline_sample', 'specdec_sample')
output = Path('results/target3b')
output.mkdir(exist_ok=True)
plot_input = output / 'plot-input-200.json'
plot_input.write_text(json.dumps([latest[label] for label in labels], indent=2))
plot_comparison(str(plot_input), str(output / 'comparison-200.png'))
PY
```

This remains fixed-weight inference and answer scoring. RL would additionally
use rewards to update the target policy's weights and repeat rollout generation;
that training loop has not been run.

### Idle-GPU greedy and sampled comparison (20 prompts)

Fresh runs after Valorant closed used the same 20 questions, seed 0, 512-token
output limit, 2,048-token context, and 0.55 GPU memory budget. Both decoding
regimes used `VLLM_BATCH_INVARIANT=1`. The final evaluation records were:

| Mode | Temperature | Tokens/sec | Mean latency (s) | Mean output tokens | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0 | 57.59 | 2.830 | 163.0 | n/a | n/a | 65% (13/20) |
| `specdec` | 0 | 65.65 | 2.483 | 163.0 | 4.653 | 73.06% | 65% (13/20) |
| `baseline_sample` | 1 | 59.92 | 2.924 | 175.2 | n/a | n/a | 70% (14/20) |
| `specdec_sample` | 1 | 50.71 | 3.348 | 169.8 | 3.597 | 51.95% | 60% (12/20) |

Observed throughput ratios were 1.14x for greedy speculation and 0.85x for
sampled speculation. Sampling therefore reduced acceptance and produced a
slowdown for this model pair in this preflight. These are single-seed,
20-question measurements, not a statistical claim about accuracy or a maximum
hardware throughput claim. Sampled output lengths also differed, so latency
includes that difference in generated work.

All 20 greedy completion strings matched. All 20 sampled completion strings
differed across baseline/speculative modes, which is allowed under sampling.
Within each sampled mode, the generation-only and evaluation reruns reproduced
the exact same strings. Accuracy was independently recomputed from each saved
completion, and metric ranges, prompt/gold alignment, and runtime settings were
checked. `results/idle-preflight-summary.json` records the audited table; full
output archives use the `results/idle-*` prefix. All raw records remain appended
in `results/results.json`.

### Earlier greedy GPU preflight (20 prompts)

Both modes and both `eval` reruns produced identical completion strings for all
20 questions. The final evaluation records in `results/results.json` are:

| Mode | Tokens/sec | Mean latency (s) | Mean acceptance length | Acceptance rate | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 66.24 | 2.461 | n/a | n/a | 65% (13/20) |
| Speculative | 70.18 | 2.323 | 4.653 | 73.06% | 65% (13/20) |

These are real RTX 5070 measurements with `VLLM_BATCH_INVARIANT=1`. The
generation-only preflight measured 66.03 and 69.90 tokens/sec respectively.
The accuracy scores were checked against the saved completions, including
manual inspection of responses that did not follow the requested `####` format.
No teammate-owned data, reward, or metrics logic was changed.

The earlier preflight used a 0.7 GPU memory budget and is superseded by the
matched idle-GPU table above. A later 200-prompt greedy baseline completed under
concurrent gaming load and is excluded from clean timing comparisons. Its
exploratory record is preserved in the append-only results history.

Create the preflight configs without changing the originals, from the Ubuntu
repo root after activating the GPU environment:

```bash
mkdir -p .cache/gpu-validation
python - <<'PY'
import json
from pathlib import Path
for mode in ('baseline', 'specdec'):
    config = json.loads(Path(f'config/{mode}.json').read_text())
    config['n_prompts'] = 20
    Path(f'.cache/gpu-validation/{mode}-20.json').write_text(json.dumps(config, indent=2))
PY
python run.py baseline --config .cache/gpu-validation/baseline-20.json --outputs results/small-baseline.json
python run.py specdec --config .cache/gpu-validation/specdec-20.json --outputs results/small-specdec.json
python run.py eval --config .cache/gpu-validation/baseline-20.json --outputs results/small-eval-baseline.json
python run.py eval --config .cache/gpu-validation/specdec-20.json --outputs results/small-eval-specdec.json
```

Benchmark records are appended to the JSON list at
`results/results.json`, as configured by `results_path`. The full record schema
is documented in `src/generate.py` and `src/metrics.py`.

Records contain the config label, prompt count, output tokens per second,
mean latency in seconds, mean output length, acceptance metrics, and accuracy.
Baseline acceptance metrics are `null`. All four generation targets
leave accuracy as `null`; the `eval` target runs the baseline configuration and
fills in its accuracy using the reward function. Select `config/specdec.json`
with `eval --config` to evaluate speculative accuracy. `eval_sample` scores both
sampled modes and saves their accuracy under the two sampled labels.

The `plot` target requires measured records in `results/results.json` and
reports a clear error if that file is missing.
It then generates a dual-axis bar chart comparing tokens per second and mean
acceptance length across configurations. Generated results, plots, model
weights, and caches are ignored by Git; `results/.gitkeep` keeps the output
directory in the repo.

The completed GPU suite's `plot` log confirmed
`Plot input: /mnt/c/Dev/Projects/DSC180A-Project/results/results.json`.
The standard plot selects the latest record per label; `comparison.png` now
contains 200-prompt results for all four modes. The additional
`results/comparison-20.png` retains the four-mode preflight comparison, and
`results/comparison-200.png` shows all four full runs with the prompt count
in its title.
Their inputs, `results/plot-input-20.json` and `results/plot-input-200.json`,
were filtered from the real results history and checked against the audited
summary files. `results/plot-provenance.json` records the source file's SHA256.
Both matched plots were visually inspected; no synthetic data was used.

## Known Bugs
In `README.md` and `requirements.txt`, we specify a plan for running on a specific environment, which is integral to the main topic (limited compute for RL speculative decoding). It is possible that the given instructions do not run on all GPU setups and OS because of the specific devices the authors are attempting to run on. Broader coverage will possibly be added in future iterations if they do not obscure the focus of the project scope.

An earlier checkpoint reported incorrect credits from reward extraction. The
current scorer remains a decimal-only heuristic and does not interpret
fractions. Saved completions and numeric sanity checks support the reported
scores, but they do not prove the parser handles every possible response.
The GPU tables above are measured inference benchmarks. A real 100-step GRPO
run and post-training checkpoint evaluation also completed; speculative
decoding has not been used inside training. Multi-seed trials and larger policy
shifts remain future experiments.

## Human and AI Contributions

Philip, Maggie, and Chentao (the authors) developed the project's research objectives with guidance from Zaiyang Zhang (domain PhD student mentor) and Amirhossein
Panahi (course TA). The authors developed the experimental plan and wrote the
initial abstract and introduction.

ChatGPT and Claude generated substantial portions of the implementation from
requirements and prompts supplied by the authors. The authors directed
revisions, integrated the generated code, and performed testing and review.
AI tools also assisted with proofreading, checking technical claims, and
LaTeX formatting.

The authors take responsibility for the submitted work. `AI_USE.md` documents prompt use, affected components, verification procedures, and remaining
validation limitations.
