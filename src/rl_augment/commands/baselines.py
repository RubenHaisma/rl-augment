"""``rl-augment baselines <config>`` — the honest comparison.

The interesting question is never "does augmentation help" but "was *searching* for
the policy worth it, versus just throwing random augmentations at it?". This command
scores, under the identical proxy + seed:

- **none** — no augmentation (the floor),
- **randaugment** — N random ops at a random magnitude per image,
- **trivialaugment** — one random op at one random magnitude per image,
- **searched** — the policy found by ``rl-augment search`` (if one is saved).

A metric without these baselines is marketing. This is the command that keeps the
repo honest about whether the RL actually earned its keep.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from rl_augment.lib.augment import Policy
from rl_augment.lib.config import AugConfig
from rl_augment.lib.data import load_digits_starved
from rl_augment.lib.reward import (
    evaluate_transform,
    identity_transform,
    randaugment_transform,
    trivialaugment_transform,
)
from rl_augment.output import CliError, emit, fail


def baselines(
    config: str = typer.Argument(..., help="path to a search config yaml"),
    out: str = typer.Option("artifacts", "--out", help="artifacts root (to find a found policy)"),
    json_out: bool = typer.Option(False, "--json", help="machine-readable output"),
) -> None:
    try:
        cfg = AugConfig.from_yaml(config)
        if cfg.backend != "sklearn":
            raise CliError("baselines runs on the verified sklearn backend only", code=2)
        data = load_digits_starved(n_train=cfg.n_train, n_val=cfg.n_val, seed=cfg.seed)
    except CliError as exc:
        fail(exc, json_out=json_out)
        return

    def score(transform) -> float:
        return round(
            evaluate_transform(
                data, transform, k_aug=cfg.k_aug, seed=cfg.eval_seed, proxy=cfg.proxy
            ),
            4,
        )

    strategies = {
        "none": score(identity_transform()),
        "randaugment": score(randaugment_transform(2)),
        "trivialaugment": score(trivialaugment_transform()),
    }

    policy_path = Path(out) / cfg.name / "policy.json"
    if policy_path.is_file():
        policy = Policy.from_dict(json.loads(policy_path.read_text()))
        strategies["searched"] = score(policy.apply)

    best = max(strategies, key=strategies.get)
    payload = {
        "ok": True,
        "name": cfg.name,
        "dataset": cfg.dataset,
        "proxy": cfg.proxy,
        "metrics": strategies,
        "best_strategy": best,
        "search_beats_random": (
            None
            if "searched" not in strategies
            else strategies["searched"]
            >= max(strategies["randaugment"], strategies["trivialaugment"])
        ),
    }
    rows = "\n".join(
        f"  {'→' if k == best else ' '} {k:<15} {v}"
        for k, v in sorted(strategies.items(), key=lambda kv: -kv[1])
    )
    human = (
        f"[green]baselines[/green] {cfg.name}  (held-out acc, proxy={cfg.proxy}, same seed)\n"
        f"{rows}\n"
        f"  best: [bold]{best}[/bold]"
    )
    emit(payload, json_out=json_out, human=human)
