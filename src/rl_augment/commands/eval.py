"""``rl-augment eval <config>`` — the final, honest number on the held-out TEST split.

``search`` and ``baselines`` use the ``val`` split (it drove the search). ``eval``
touches the never-seen ``test`` split exactly once, training the proxy with the
saved policy versus no augmentation, so the reported lift is not the number the
search optimised against. Reporting the no-aug baseline alongside is non-negotiable.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import typer

from rl_augment.lib.augment import Policy
from rl_augment.lib.config import AugConfig
from rl_augment.lib.data import load_digits_starved
from rl_augment.lib.reward import evaluate_transform, identity_transform
from rl_augment.output import CliError, emit, fail


def eval(  # noqa: A001 - the subcommand name *is* "eval" by design
    config: str = typer.Argument(..., help="path to the search config yaml"),
    out: str = typer.Option("artifacts", "--out", help="artifacts root (to find the found policy)"),
    json_out: bool = typer.Option(False, "--json", help="machine-readable output"),
) -> None:
    try:
        cfg = AugConfig.from_yaml(config)
        policy_path = Path(out) / cfg.name / "policy.json"
        if not policy_path.is_file():
            raise CliError(
                f"no found policy at {policy_path} — run `rl-augment search` first", code=2
            )
        policy = Policy.from_dict(json.loads(policy_path.read_text()))
        data = load_digits_starved(n_train=cfg.n_train, n_val=cfg.n_val, seed=cfg.seed)
    except CliError as exc:
        fail(exc, json_out=json_out)
        return

    # Score on the TEST split by swapping it into the val slot (evaluate_transform
    # reads x_val) — test was untouched by search/baselines.
    on_test = replace(data, x_val=data.x_test, y_val=data.y_test)

    def score(transform) -> float:
        return round(
            evaluate_transform(
                on_test, transform, k_aug=cfg.k_aug, seed=cfg.eval_seed, proxy=cfg.proxy
            ),
            4,
        )

    searched = score(policy.apply)
    no_aug = score(identity_transform())
    payload = {
        "ok": True,
        "name": cfg.name,
        "split": "test",
        "n_test": int(len(data.y_test)),
        "policy": policy.to_dict(),
        "metrics": {
            "test_acc_searched": searched,
            "test_acc_no_aug": no_aug,
            "lift_over_no_aug": round(searched - no_aug, 4),
        },
    }
    m = payload["metrics"]
    human = (
        f"[green]eval[/green] {cfg.name}  "
        f"(held-out TEST, n={payload['n_test']}, proxy={cfg.proxy})\n"
        f"  searched policy {m['test_acc_searched']}  "
        f"(no-aug {m['test_acc_no_aug']}, lift {m['lift_over_no_aug']:+})\n"
        f"  policy ops: {[o['op'] for o in payload['policy']['ops']]}"
    )
    emit(payload, json_out=json_out, human=human)
