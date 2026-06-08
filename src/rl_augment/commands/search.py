"""``rl-augment search <config>`` — the one entry to the RL augmentation search.

Reads the config's ``backend`` and routes, returning the same JSON shape either way:

- ``sklearn`` — group-relative policy gradient over augmentation policies, scored
  by a small scikit-learn proxy's held-out accuracy. In-process, CPU, ~1s,
  CI-verified, and demonstrably beats no-augmentation.
- ``cnn`` — the same search with a small torch CNN reward on CIFAR-10, on a rented
  Modal GPU (``compute: modal``) or your own (``compute: local``).

``--dry-run`` prints the plan without spending anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from rl_augment.lib import backends, tracking
from rl_augment.lib.config import AugConfig
from rl_augment.lib.data import load_digits_starved
from rl_augment.lib.reward import make_reward
from rl_augment.lib.search import search as run_search
from rl_augment.output import CliError, emit, fail


def search(
    config: str = typer.Argument(..., help="path to a search config yaml"),
    out: str = typer.Option("artifacts", "--out", help="where to write the found policy"),
    backend: str = typer.Option(None, "--backend", help="override config backend: sklearn|cnn"),
    dry_run: bool = typer.Option(False, "--dry-run", help="print the plan, don't run"),
    json_out: bool = typer.Option(False, "--json", help="machine-readable output"),
) -> None:
    try:
        cfg = AugConfig.from_yaml(config)
        if backend:
            cfg.backend = backend
            cfg.validate()

        if cfg.backend == backends.CNN:
            _emit_cnn(backends.run_cnn(cfg, dry_run=dry_run), json_out=json_out, dry_run=dry_run)
            return
        _search_sklearn(cfg, out, dry_run=dry_run, json_out=json_out)
    except CliError as exc:
        fail(exc, json_out=json_out)


def _emit_cnn(result: dict, *, json_out: bool, dry_run: bool) -> None:
    if dry_run:
        human = (
            f"[green]plan[/green] cnn · compute={result['compute']} → {result['dispatch']}\n"
            f"  model {result['model']} · dataset {result['dataset']}\n"
            f"  search {result['search']}\n"
            f"  would run: {result['would_run']}\n"
            f"  {result['note']}"
        )
    else:
        m = result["metrics"]
        human = (
            f"[green]searched[/green] {result['name']} via CNN ({result['compute']})\n"
            f"  best reward {m['best_reward']} (no-aug {m['no_aug']}, "
            f"lift {m['lift_over_no_aug']:+})\n"
            f"  results -> {result['results_path']}"
        )
    emit(result, json_out=json_out, human=human)


def _search_sklearn(cfg: AugConfig, out: str, *, dry_run: bool, json_out: bool) -> None:
    if dry_run:
        plan = {
            "ok": True,
            "backend": "sklearn",
            "compute": "local",
            "name": cfg.name,
            "dispatch": "in-process",
            "dataset": cfg.dataset,
            "proxy": cfg.proxy,
            "would_run": (
                f"group-relative PG, {cfg.steps} steps × group {cfg.group_size} "
                f"on {cfg.dataset} (n_train={cfg.n_train}, proxy={cfg.proxy})"
            ),
        }
        emit(
            plan,
            json_out=json_out,
            human=f"[green]plan[/green] sklearn search: {plan['would_run']}",
        )
        return

    data = load_digits_starved(n_train=cfg.n_train, n_val=cfg.n_val, seed=cfg.seed)
    reward_fn = make_reward(data, k_aug=cfg.k_aug, proxy=cfg.proxy)
    result = run_search(reward_fn, cfg.to_search_config())

    out_dir = Path(out) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_path = out_dir / "policy.json"
    policy_path.write_text(json.dumps(result.best_policy.to_dict(), indent=2))

    with tracking.run(experiment=cfg.name, run_name="search"):
        tracking.log_params(cfg.as_params())
        for step, (mean_r, best) in enumerate(
            zip(result.history["mean_reward"], result.history["best_so_far"], strict=True)
        ):
            tracking.log_metric_step("mean_reward", mean_r, step)
            tracking.log_metric_step("best_so_far", best, step)
        tracking.log_metrics(
            {
                "no_aug": result.baseline_reward,
                "best_reward": result.best_reward,
                "lift_over_no_aug": result.lift,
            }
        )

    payload = backends.normalize(result, cfg, compute="local", results_path=str(policy_path))
    m = payload["metrics"]
    top = sorted(result.include_probs.items(), key=lambda kv: -kv[1])[:4]
    human = (
        f"[green]searched[/green] {cfg.name}  (group-relative PG, {cfg.steps} steps, "
        f"group={cfg.group_size}, proxy={cfg.proxy})\n"
        f"  best held-out acc {m['best_reward']}  "
        f"(no-aug {m['no_aug']}, lift {m['lift_over_no_aug']:+})\n"
        f"  favoured ops: {', '.join(f'{k} {v:.2f}' for k, v in top)}\n"
        f"  policy -> {policy_path}"
    )
    emit(payload, json_out=json_out, human=human)
