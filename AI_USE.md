# AI Use Disclosure

We used AI tools heavily in this project, for code, for running experiments,
and for writing. This file states what they did, what we did, and how we
checked the results. The per-study READMEs under `benchmarks/` record each GPU
run, its commands, and its audit.

## What the authors did

- Chose the research question and the project direction with our mentors
  (Zaiyang Zhang, Zhijian Liu) and TA (Amirhossein Panahi).
- Designed the experiments: which models, drafts, draft lengths, concurrency
  levels, training runs, and drift measurements to run, and what each should
  test.
- Wrote the requirements and prompts for every coding and experiment task,
  including constraints (pinned versions, memory limits, no driver or system
  CUDA changes, no edits to teammates' modules without reason, no invented
  numbers).
- Reviewed AI-written code, connected modules, and ran the pipeline from the
  documented commands.
- Read the results, checked report numbers against the committed JSON files,
  and decided how to interpret them.
- Wrote the introduction and made the overview diagram (Figure 1).

## What AI tools did

### Code (ChatGPT, Codex, Claude)

AI tools generated most of the implementation from our specifications,
including generation, correctness checks, metrics, the concurrency sweep,
GRPO training, checkpoint benchmarking, drift measurement, the draft-candidate
study, and the audit scripts. Later fixes were also made by code agents.

### GPU experiments (Codex)

At Philip's direction, Codex set up the WSL2 GPU environment, pinned the
software stack, and ran every reported experiment on the RTX 5070 without
supervision: the inference benchmarks, draft-length and concurrency sweeps,
both GRPO runs, checkpoint benchmarks, drift measurements, the
teacher-forced draft comparison, and the three-seed replication. It wrote the
audit scripts that recompute each number from raw outputs, and it generated
all result figures and plots from those outputs. It made no driver or system
CUDA changes.

### Writing (Claude, ChatGPT)

- ChatGPT reviewed early report drafts against the course guidelines,
  suggested rephrasings of technical concepts, and checked citations for
  errors.
- Claude drafted the Prior Work section and rewrote or drafted the abstract,
  the contributions paragraph of the introduction, parts of the Data, Methods,
  and Results sections, the Discussion, the Conclusion, and the appendix. It
  also helped verify bibliography entries.
- For the Quarter 2 proposal, Claude restructured the team's draft around our
  mentor's meeting feedback.
- AI tools helped with LaTeX formatting.

## How we verified AI output

- A CPU test suite with mocked vLLM (129 tests at submission), run before
  each GPU stage.
- Exact greedy output comparison between baseline and speculative decoding
  (0/200 differences on the full greedy runs).
- Audit scripts that recompute accuracy, acceptance, and timing from saved
  completions, and check prompt alignment, config and source hashes, and model
  revisions.
- Every number in the report was checked against the committed JSON in
  `benchmarks/`. We also read every figure before using it.
  The authors take responsibility for all submitted work.
