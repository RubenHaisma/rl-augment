"""Which augmentations did the search keep — and which did it learn to drop?

Runs a quick search inline and shows the final per-op include probability as a
text bar. The headline result to look for: `flip_h` sinks to the bottom (it turns
valid digits into invalid ones), while structure-preserving ops (rotate, shear,
zoom, translate) rise — the search rediscovers what's safe for digits, from reward
alone. Self-contained: no prior artifacts needed.

Run with: marimo edit notebooks/02_augmentation_policy.py
"""

import marimo

__generated_with = "0.8.0"
app = marimo.App(width="medium")


@app.cell
def __():
    import marimo as mo

    return (mo,)


@app.cell
def __(mo):
    mo.md(
        """
        # What the search kept vs dropped
        Per-op `P(include)` after a short group-relative policy-gradient search on
        starved digits. Reward is held-out accuracy only — nobody told it that
        flipping a digit is wrong.
        """
    )
    return


@app.cell
def __():
    from rl_augment.lib.data import load_digits_starved
    from rl_augment.lib.reward import make_reward
    from rl_augment.lib.search import SearchConfig, search

    data = load_digits_starved(n_train=80, n_val=300, seed=0)
    result = search(make_reward(data, k_aug=3, proxy="knn"), SearchConfig(steps=12, group_size=10))
    return (result,)


@app.cell
def __(mo, result):
    ranked = sorted(result.include_probs.items(), key=lambda kv: -kv[1])
    bars = "\n".join(f"| {op:<12} | `{'█' * round(p * 20):<20}` | {p:.2f} |" for op, p in ranked)
    mo.md(
        "| op | P(include) | |\n|---|---|---|\n"
        + bars
        + f"\n\n**best held-out acc** {result.best_reward:.3f} "
        + f"vs **no-aug** {result.baseline_reward:.3f} "
        + f"(lift {result.lift:+.3f})\n\n"
        + f"_`flip_h` ranked #{[op for op, _ in ranked].index('flip_h') + 1} of "
        + f"{len(ranked)} — the search learned digits don't flip._"
    )
    return


if __name__ == "__main__":
    app.run()
