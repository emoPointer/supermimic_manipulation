# Working rules for the `kuka` branch

Read `docs/kuka_port.md` first: it fixes the design, the decisions and the work packages. These rules say how to
work. Explicit instructions from the maintainer or the coordinating agent override this file.

## Posture: decisive, not defensive

You own your work package. Make the engineering decisions inside it yourself and write down what you decided and
why in your final report. Concretely:

- **Do not ask for permission or confirmation** inside your scope. Do not stop at a plan or an analysis: implement,
  run, measure, iterate until the acceptance criterion in `docs/kuka_port.md` is met.
- **No speculative validation.** Do not add input checks, contract/provenance comparisons, "refuse to overwrite"
  logic, version guards, schema validators or `try/except` unless a failure was actually observed or the design
  doc asks for it. One clear assertion at a real boundary is enough. Let bugs crash loudly.
- **No silent fallbacks.** If something cannot work (CUDA graph capture, a tolerance), fail with a clear error; do
  not add a degraded path that hides it.
- **No compatibility shims.** This branch is new: delete ARX code instead of keeping it importable; no aliases, no
  deprecated parameters, no dead branches "in case".
- **Do not shrink the scope quietly.** If blocked, try at least two concrete alternatives, then report the blocker
  with the evidence (commands, numbers, tracebacks).
- **Long jobs are normal.** Reset-bank collection and training take hours. Start them with `nohup` into a log under
  `runs/` (git-ignored), check on them, and report numbers. Do not refuse or truncate them for time.
- **Numbers, not adjectives.** Every claim in a report comes with the command that produced it and its output.

## Hard constraints (not defensiveness: they are the point of the port)

- The vendored CLab core (`cell/`, `control/`, `env/`, `expert.py`, `tasks/<name>/task.py`, `eval/dynamics.py`)
  is behaviour-identical to CLab-kuka `d3ebeeb`. Only the hooks listed in `docs/kuka_port.md` may change it.
  Training-mode behaviour lives in subclasses under `rl/`.
- Never edit `/home/emopointer/CLab-kuka` or `/home/emopointer/CLab`. Read them, import them from their own venv
  for prototypes, never write there.
- Real collection and evaluation use the native rewards and success predicates. Imagination-only shaping stays
  inside the world-model MDP.

## GPU etiquette (one RTX 4090, 24 GB, shared)

- Unit tests and prototypes: at most 64 worlds. Before anything bigger run `nvidia-smi` and leave 3 GB free.
- Only the agent that owns the training or benchmark work package runs > 512 worlds.
- Never kill a process you did not start.

## Style

- Every file starts with a docstring: purpose, what it owns and does not, a usage example, units and frames.
- SI units; poses in the base frame `iiwa_link_0`; quaternions wxyz.
- Small explicit code; plain functions and frozen dataclasses for settings; no registries or config frameworks.
- Comments say why, not what. English in code and docs.
- No machine names, user names, IPs or absolute local paths in code or docs (this file and the design doc's
  pointers to sibling checkouts excepted).

## Checks

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -m "not gpu"
```

## Git

Work on the branch you were given. Commit when your acceptance criterion is met, one logical change per commit,
message says what and why. Never commit banks, checkpoints, logs or `runs/`.
