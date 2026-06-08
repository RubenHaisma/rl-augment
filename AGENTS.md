# AGENTS.md

Agent instructions for **rl-augment**, in the cross-tool [AGENTS.md](https://agents.md) format — read natively by Codex, Cursor, GitHub Copilot, Windsurf, Amp, Devin, and others. Claude Code reads `CLAUDE.md`, which is a **symlink to this file**, so there is a single source of truth for every tool. Humans: see [README.md](README.md).

## What this repo is

A harness that **learns an image-augmentation policy with RL and then honestly checks whether the search was worth it**. A group-relative policy gradient (the GRPO trick — no value network) searches which augmentations to apply and how strongly; the reward is a verifiable held-out classifier accuracy (no learned reward model). It is benchmarked against RandAugment / TrivialAugment, and reported on a held-out **test** split — where the small-data val gain is honestly shown to only partly transfer.

`rl-augment search <config>` routes by the config's `backend`:

1. **`sklearn`** (verified, CPU, CI): proxy = a small scikit-learn classifier on starved `digits`; runs in ~1s and demonstrably beats no-aug **and** random search on val.
2. **`cnn`** (real, GPU): proxy = a small torch CNN on CIFAR-10, on a rented Modal GPU (`compute: modal`) or your own (`compute: local`). Same search loop, same JSON shape.

The search loop is in `src/rl_augment/lib/search.py`; it is backend-agnostic (only needs `reward_fn(policy, seed) -> float`).

## Driving the CLI as an agent

Every command is **non-interactive**, takes **`--json`**, and uses **load-bearing exit codes** — drive the whole loop and parse results with no TTY, no UI, no service.

```bash
rl-augment doctor --json
# -> {"ok": true, "checks": {... "gpu_extra_installed": false}}

rl-augment search configs/digits-search.yaml --json            # the RL search (sklearn, CPU)
# -> {"ok": true, "backend": "sklearn", "metrics": {"no_aug": 0.86, "best_reward": 0.9, "lift_over_no_aug": 0.04, ...},
#     "best_policy": {...}, "include_probs": {...}, "history": {...}}

rl-augment baselines configs/digits-search.yaml --json         # the honest comparison
# -> {"ok": true, "metrics": {"none": 0.86, "randaugment": 0.86, "trivialaugment": 0.84, "searched": 0.9},
#     "best_strategy": "searched", "search_beats_random": true}

rl-augment eval configs/digits-search.yaml --json              # the TEST-split number (often shows the gap)
# -> {"ok": true, "split": "test", "metrics": {"test_acc_searched": ..., "test_acc_no_aug": ..., "lift_over_no_aug": ...}}

rl-augment search configs/cifar-search.yaml --dry-run --json   # backend: cnn — inspect the plan, NO GPU spend
rl-augment sample configs/digits-search.yaml --n 8 --json      # render the policy on real images (PNG)
```

**Backend routing:** `search` reads `backend:` from the config (`sklearn` | `cnn`), or `--backend` overrides it. Always `--dry-run` a `cnn` run first to surface the plan/cost before spending. The dispatch returns the same shape regardless of engine — don't special-case it.

**Contract:** with `--json`, stdout is exactly one JSON object (success *or* `{"ok": false, "error": "..."}`); exit `0` = success, non-zero = failure with one stderr line. Parse stdout, branch on the exit code. Discover the surface with `rl-augment --help`.

## Set up your own augmentation search (fast)

Mostly **config, not code**. `rl-augment search <config>` is the one entry.

1. Copy `configs/digits-search.yaml`. Tune `proxy` (`knn` | `svc` | `mlp`), `n_train`, `k_aug`, and the search knobs (`steps`, `group_size`, `lr`).
2. For real images on a GPU: copy `configs/cifar-search.yaml` (`backend: cnn`), pick `compute: modal` (`uv sync --extra modal`, `modal token set`) or `compute: local` (`uv sync --extra gpu`), then point `src/rl_augment/lib/cnn_runner.py` at your dataset.
3. `rl-augment search <yours> --dry-run --json` to inspect, then drop `--dry-run`.

**Add an augmentation op:** write a function in `lib/augment.py` with signature `(img, magnitude, rng) -> img` and add it to the `OPS` registry — the search picks it up automatically.

## Setup (for the agent's environment)

```bash
uv sync --extra dev        # verified path: numpy/scipy/sklearn, no torch
uv run rl-augment doctor --json
```

## Hard rules (when editing this repo)

1. **CLI-first.** Every capability is an `rl-augment` subcommand. No notebook-only or script-only flows.
2. **`--json` on every command**, with load-bearing exit codes (see `src/rl_augment/output.py`). The `cnn` backend without the gpu extra fails cleanly, non-zero — never a silent no-op.
3. **The reward stays verifiable**: held-out accuracy, deterministic given a seed. No learned reward model on either backend.
4. **Report a baseline with every metric.** The searched policy is always reported vs no-aug *and* the random-search baselines.
5. **Be honest about transfer.** `eval` reports the held-out **test** split, not the val split the search optimised. Never quietly report only the val gain — the test number is the point.
6. **The search must demonstrably beat no-aug on val.** If `test_search_beats_no_aug_on_val` fails, fix the search — never weaken the assertion.
7. **Marimo `.py`, never `.ipynb`.**

## GRPO invariants (don't regress these)

- Advantage is **group-relative**: `(r − group_mean) / (group_std + ε)`. No value network — this is the defining trick.
- The score function `∇θ log p(policy)` is closed-form for the factored Bernoulli × categorical policy (see `lib/search.py`).
- Rewards stay **verifiable** (deterministic accuracy under a fixed eval seed).

## Build / test / verify

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest                     # smoke + the "search beats no-aug on val" invariant
make repro                        # determinism: search twice, identical metrics
make readme                       # run the README's <!-- ci-test --> commands
make notebooks                    # execute every marimo notebook headless
```

## What NOT to add

- `.ipynb` notebooks. A learned/neural reward model (defeats the verifiable-reward point). `torch`/`torchvision` in main deps — they live in the `gpu` extra. Commands without `--json`. A val-only metric report with no test-split number.
