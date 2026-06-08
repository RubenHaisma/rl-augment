"""Backend dispatch: one search loop, two reward engines.

``rl-augment search <config>`` reads ``backend:`` and routes to:

- **``sklearn``** — in-process on CPU (verified, CI). The reward is held-out
  accuracy of a small scikit-learn proxy; the whole search runs in ~1s.
- **``cnn``** — a small torch CNN on CIFAR-10. ``compute: local`` runs it
  in-process on your GPU (needs the ``gpu`` extra); ``compute: modal`` dispatches
  to a rented GPU via ``scripts/modal_cnn.py``. Same search loop, same JSON shape.

Both return an identically-shaped dict so an agent never special-cases the engine.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from rl_augment.lib.config import AugConfig
from rl_augment.lib.search import SearchResult
from rl_augment.output import CliError

SKLEARN = "sklearn"
CNN = "cnn"
GPU_DEPS = ["torch", "torchvision"]
MODAL_DEPS = ["modal"]


def _missing(mods: list[str]) -> list[str]:
    import importlib.util

    return [m for m in mods if importlib.util.find_spec(m) is None]


def normalize(result: SearchResult, cfg: AugConfig, *, compute: str, results_path: str | None):
    """The single result shape both backends emit."""
    return {
        "ok": True,
        "backend": cfg.backend,
        "compute": compute,
        "name": cfg.name,
        "dataset": cfg.dataset,
        "metrics": {
            "no_aug": round(result.baseline_reward, 4),
            "best_reward": round(result.best_reward, 4),
            "lift_over_no_aug": round(result.lift, 4),
            "steps": cfg.steps,
        },
        "best_policy": result.best_policy.to_dict(),
        "include_probs": {k: round(v, 3) for k, v in result.include_probs.items()},
        "history": {k: [round(x, 4) for x in v] for k, v in result.history.items()},
        "results_path": results_path,
    }


def cnn_plan(cfg: AugConfig) -> dict:
    """Dry-run plan for the cnn backend — what it *would* do, no GPU spend."""
    if cfg.compute == "modal":
        dispatch = "modal"
        would = f"modal run scripts/modal_cnn.py --config configs/{cfg.name}.yaml"
        note = "needs `uv sync --extra modal` + `modal token set` (machine-level auth)"
    else:
        dispatch = "in-process"
        would = f"rl_augment.lib.cnn_runner.run_search({cfg.name})"
        note = (
            f"needs `uv sync --extra gpu` ({'installed' if not _missing(GPU_DEPS) else 'MISSING'})"
        )
    return {
        "ok": True,
        "backend": "cnn",
        "compute": cfg.compute,
        "dispatch": dispatch,
        "name": cfg.name,
        "dataset": cfg.dataset,
        "model": cfg.model,
        "search": f"{cfg.steps} steps × group {cfg.group_size}, {cfg.epochs} epochs/policy",
        "would_run": would,
        "note": note,
    }


def run_cnn(cfg: AugConfig, *, dry_run: bool) -> dict:
    if dry_run:
        return cnn_plan(cfg)
    if cfg.compute == "modal":
        return _run_cnn_modal(cfg)
    return _run_cnn_local(cfg)


def _run_cnn_local(cfg: AugConfig) -> dict:
    missing = _missing(GPU_DEPS)
    if missing:
        raise CliError(
            f"cnn backend (compute: local) needs the gpu extra — missing {missing}. "
            f"Run `uv sync --extra gpu`.",
            code=3,
        )
    from rl_augment.lib import cnn_runner  # imported lazily: torch only on this path

    result, results_path = cnn_runner.run_search(cfg)
    return normalize(result, cfg, compute="local", results_path=results_path)


def _run_cnn_modal(cfg: AugConfig) -> dict:
    if _missing(MODAL_DEPS):
        raise CliError(
            "cnn backend (compute: modal) needs the modal launcher — `uv sync --extra modal`.",
            code=3,
        )
    config_path = Path("configs") / f"{cfg.name}.yaml"
    cmd = [
        sys.executable,
        "-m",
        "modal",
        "run",
        "scripts/modal_cnn.py",
        "--config",
        str(config_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise CliError(f"modal run failed: {(proc.stderr or proc.stdout).strip()[-300:]}", code=4)
    out = Path("results") / cfg.name / "modal_result.json"
    if not out.is_file():
        raise CliError(f"modal run produced no result at {out}", code=4)
    return json.loads(out.read_text())


def read_backend(config_path: str, override: str | None) -> str:
    """The backend the config selects (or the ``--backend`` override)."""
    if override:
        if override not in (SKLEARN, CNN):
            raise CliError(f"unknown backend '{override}' (known: sklearn, cnn)")
        return override
    cfg = AugConfig.from_yaml(config_path)
    return cfg.backend
