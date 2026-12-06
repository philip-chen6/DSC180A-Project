# Do Drafters Go Stale? Speculative Decoding for RL Rollouts on a Consumer GPU

UCSD DSC 180A capstone (Efficient AI domain). Philip Chen, Maggie Zhang, Chentao Gong.
Mentors: Zaiyang Zhang, Zhijian Liu.

RL post-training spends most of its time generating rollouts. Speculative
decoding can speed up generation without changing the output distribution, but
the policy changes every training step, so a fixed draft model might go stale.
We measure how much speculative decoding helps, and whether the draft goes
stale during GRPO training, on a single 12 GB RTX 5070 with Qwen2.5 models and
GSM8K.

## Results

| Experiment                                           | Result                                                                                       |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| 3B target, 0.5B draft, 2 draft tokens, concurrency 1 | **1.50x ± 0.05x** over 3 seeds, ~80% acceptance                                              |
| Same pair, concurrency 1 → 32                        | speedup falls 1.47x → 1.11x; acceptance stays ~80%                                           |
| 1.5B target, same 0.5B draft                         | **0.94x** (slower) despite 82% acceptance: the draft is too expensive relative to the target |
| 100-step GRPO, 3B                                    | KL 0.0036; fixed-draft acceptance 80.1–81.6%, speedup 1.48–1.52x                             |
| 400-step GRPO, 1.5B                                  | KL 0.016, TV 3.9%; fixed-draft acceptance _rose_ 79.0% → 82.0%                               |
| Draft candidates, 1.5B (teacher-forced)              | live vs frozen LoRA adapter: +1.1–1.9 pts; 4-bit quantization: −7 to −13 pts                 |

At this scale, draft cost, engine overhead, and batch size limited the speedup
more than staleness did. Every number traces to a committed JSON:

- [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md): headline numbers with links to their sources
- [`benchmarks/rtx5070-gsm8k/`](benchmarks/rtx5070-gsm8k/): inference benchmark and draft-length sweep ([sampling comparison](benchmarks/rtx5070-gsm8k/sampling-comparison-200.png), [draft-length sweep](benchmarks/rtx5070-gsm8k/draft-length-sweep-20.png))
- [`benchmarks/rtx5070-batch-sweep/`](benchmarks/rtx5070-batch-sweep/): concurrency sweep
- [`benchmarks/rtx5070-grpo/`](benchmarks/rtx5070-grpo/README.md): 3B GRPO run and checkpoint benchmarks
- [`benchmarks/rtx5070-grpo-drift/`](benchmarks/rtx5070-grpo-drift/README.md): 1.5B drift study, draft comparison, 3-seed audit

## Repository layout

```
run.py              CLI entry point (targets listed below)
src/
  data.py           GSM8K loading and prompt formatting
  reward.py         numeric answer extraction and reward
  generate.py       vLLM generation, with or without speculative decoding
  check.py          greedy output comparison (baseline vs speculative)
  metrics.py        result schema and plots
  sweep.py          concurrency sweep
  train_grpo.py     GRPO + LoRA training (TRL), checkpoints and audit metadata
  staleness.py      fixed-draft benchmark of saved checkpoints
  selfspec.py       draft-cost and teacher-forced acceptance study
config/             one JSON per experiment
scripts/            GPU env activation, drift measurement, audits, exports
tests/              CPU tests (mocked vLLM; no GPU needed)
benchmarks/         committed results: JSON, figures, per-study READMEs
data/               screened GSM8K training subset used by the 1.5B run
```

## Setup

Tested on Ubuntu 24.04 under WSL2, Python 3.12, RTX 5070 (12 GB, SM120),
PyTorch 2.13.0, vLLM 0.32.0, TRL 1.17.1. `requirements-gpu-lock.txt` pins all
218 packages.

**CPU only (tests):**

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install pytest matplotlib
python run.py test
```

**GPU (Linux or WSL2):** on WSL2, install `python3.12-venv python3.12-dev
build-essential libnuma1` in Ubuntu first, and use the Windows NVIDIA driver
(do not install a Linux driver inside WSL).

```bash
python3.12 -m venv ~/venvs/dsc180a-gpu && source ~/venvs/dsc180a-gpu/bin/activate
python -m pip install -r requirements.txt && python -m pip check
source scripts/activate-gpu.sh   # run in every new shell
python run.py check              # greedy outputs must match: 0/3 differ
```

`scripts/activate-gpu.sh` sets up the venv-local CUDA compiler and WSL
driver paths; it does not change system CUDA. Full environment details are in
`requirements-gpu-lock.txt` and `benchmarks/rtx5070-grpo-drift/environment.json`.

## Data and models

- **GSM8K** is downloaded automatically from the Hugging Face Hub
  (`openai/gsm8k`, config `main`) the first time a generation, evaluation, or
  training target runs, and is cached in the standard Hugging Face cache
  (`~/.cache/huggingface`, or `$HF_HOME` if set). No manual download or
  account is needed. Test questions are sampled with a fixed seed set in each
  config.
- **Screened training subset:** `data/gsm8k_train_mixed.json` (committed)
  lists the 1,152 training questions used by the 1.5B GRPO run. Regenerate it
  with `python scripts/filter-gsm8k-mixed.py --config config/filter_gsm8k_mixed.json`.
- **Models** (`Qwen/Qwen2.5-3B-Instruct`, `Qwen2.5-1.5B-Instruct`,
  `Qwen2.5-0.5B-Instruct`) download from the Hub on first use into the same
  cache. The GRPO and drift configs pin exact model revisions; the inference
  benchmarks record the revisions they used in their committed summaries.
- **Outputs:** run results, completion archives, LoRA checkpoints, and merged
  models are written to `results/`, `checkpoints/`, `models/`, and `.cache/`
  (all git-ignored). Merged checkpoints take several GB each, so leave plenty
  of disk space for the GRPO studies. Compact results are committed under
  `benchmarks/`.

## Reproducing the results

Run from the repo root with the GPU venv active and `export VLLM_BATCH_INVARIANT=0`.

```bash
# Headline 3B comparison (2 draft tokens, sampled)
python run.py eval --config config/experiments/baseline_sample_3b_optimized.json
python run.py eval --config config/experiments/specdec_sample_3b_optimized_k2.json
python scripts/run-sampled-seeds.py          # 3-seed replication

# Concurrency sweep (1, 4, 8, 16, 32; 2 and 5 draft tokens)
python run.py sweep

# 3B GRPO run + fixed-draft checkpoint benchmarks
python run.py train_grpo
python run.py staleness

# 1.5B drift study: see benchmarks/rtx5070-grpo-drift/README.md for every step
python run.py train_grpo --config config/train_grpo_drift.json
python run.py staleness  --config config/staleness_drift.json
python run.py acceptance --config config/selfspec_acceptance_drift.json
python scripts/measure-policy-drift.py --config config/policy_drift_1.5b.json
```

Each study README lists its exact commands and the audit script that
recomputes its numbers from raw outputs. Raw completion archives and model
checkpoints are large and stay local (ignored under `results/`, `.cache/`,
`models/`).

| Target       | What it does                                                         | Default config                        |
| ------------ | -------------------------------------------------------------------- | ------------------------------------- |
| `test`       | CPU test suite                                                       | —                                     |
| `eval`       | generate on held-out GSM8K and score it; speculative if `draft_model` is set | `config/baseline.json`         |
| `check`      | greedy baseline vs speculative outputs must match exactly            | `config/specdec.json`                 |
| `plot`       | throughput/acceptance chart from `results/results.json`             | —                                     |
| `sweep`      | concurrency × draft-length sweep                                     | `config/sweep.json`                   |
| `train_grpo` | GRPO + LoRA training with checkpoints                                | `config/grpo.json`                    |
| `staleness`  | fixed-draft vLLM benchmark of each saved checkpoint                  | `config/staleness.json`               |
| `acceptance` | teacher-forced acceptance of draft candidates per checkpoint         | `config/selfspec_acceptance_drift.json` |
| `draftcost`  | standalone per-token cost of each draft candidate                    | `config/selfspec_cost_adapted.json`   |

Pass `--config <path>` to override the default; `eval` and `check` also take
`--outputs <path>` to save every completion.

**Code provenance.** Each experiment records SHA-256 hashes of the source
files it ran with. The hashes in the committed `benchmarks/` JSON match commit
`bd412bd`, before the repository was simplified. To re-run an audit or resume
an archived experiment, check out that commit.

## Known limitations

- Single GPU, up to 3 seeds, 100–200 test questions per condition. Accuracy
  differences between baseline and speculative runs are sampling noise
  (speculative sampling preserves the target distribution).
- Speculative decoding was not used inside GRPO training, so these are
  inference speedups on saved policies, not end-to-end training speedups.
- The reward parses decimal numbers only; it does not check symbolic answers,
  so we do not report MATH-500.
- The 4-bit AWQ draft could not be served with the LoRA target: the AWQ kernel
  expected FP16 and the target ran in BF16.
- Setup is tested only on the hardware above.

## Contributions and AI use

| Owner   | Files                                                                                                             |
| ------- | ----------------------------------------------------------------------------------------------------------------- |
| Philip  | `src/generate.py`, `src/check.py`, `src/sweep.py`, `src/staleness.py`, `scripts/`, GPU runs, experiment direction |
| Maggie  | `src/metrics.py`                                                                                                  |
| Chentao | `src/data.py`, `src/reward.py`, `src/selfspec.py`, `src/train_grpo.py`                                            |

AI tools wrote much of the code, ran the GPU experiments under our direction,
and drafted parts of the report. See [`AI_USE.md`](AI_USE.md) for exactly what
was AI-generated and how we verified it.

