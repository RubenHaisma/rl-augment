"""Typed config: one YAML in, one validated dataclass out.

Mirrors the house style (rl-studio / ml-pipeline-template): a single dataclass,
a loader that fails loud with :class:`CliError` instead of a stack trace, and a
``backend`` field that routes the same search loop to different reward engines.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rl_augment.lib.search import SearchConfig
from rl_augment.output import CliError

BACKENDS = {"sklearn", "cnn"}
COMPUTE = {"local", "modal"}
PROXIES = {"knn", "svc", "mlp"}


@dataclass(slots=True)
class AugConfig:
    name: str
    backend: str = "sklearn"  # sklearn (CPU, verified) | cnn (GPU)
    compute: str = "local"  # local | modal (only meaningful for cnn)
    # data + proxy (sklearn backend)
    dataset: str = "digits"
    n_train: int = 80
    n_val: int = 300
    proxy: str = "knn"
    k_aug: int = 3
    # search hyperparameters (both backends)
    steps: int = 20
    group_size: int = 10
    lr: float = 0.5
    entropy_coef: float = 0.01
    p_apply: float = 0.5
    seed: int = 0
    eval_seed: int = 12345
    # cnn backend extras (ignored by sklearn)
    model: str = "smallcnn"
    epochs: int = 5
    subset: int = 4000

    @classmethod
    def from_yaml(cls, path: str | Path) -> AugConfig:
        p = Path(path)
        if not p.is_file():
            raise CliError(f"config not found: {p}")
        try:
            raw = yaml.safe_load(p.read_text()) or {}
        except yaml.YAMLError as exc:  # pragma: no cover - exercised via CLI
            raise CliError(f"invalid yaml in {p}: {exc}") from exc
        if "name" not in raw:
            raise CliError(f"config {p} is missing required key: name")
        known = set(cls.__dataclass_fields__)
        cfg = cls(**{k: v for k, v in raw.items() if k in known})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.backend not in BACKENDS:
            raise CliError(f"unknown backend '{self.backend}' (known: {sorted(BACKENDS)})")
        if self.compute not in COMPUTE:
            raise CliError(f"unknown compute '{self.compute}' (known: {sorted(COMPUTE)})")
        if self.backend == "sklearn" and self.proxy not in PROXIES:
            raise CliError(f"unknown proxy '{self.proxy}' (known: {sorted(PROXIES)})")
        if self.group_size < 2:
            raise CliError("group_size must be >= 2 (GRPO needs a group to normalize over)")
        if self.steps < 1:
            raise CliError("steps must be >= 1")

    def to_search_config(self) -> SearchConfig:
        return SearchConfig(
            steps=self.steps,
            group_size=self.group_size,
            lr=self.lr,
            entropy_coef=self.entropy_coef,
            p_apply=self.p_apply,
            seed=self.seed,
            eval_seed=self.eval_seed,
        )

    def as_params(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "compute": self.compute,
            "dataset": self.dataset,
            "n_train": self.n_train,
            "proxy": self.proxy,
            "k_aug": self.k_aug,
            "steps": self.steps,
            "group_size": self.group_size,
            "lr": self.lr,
            "seed": self.seed,
        }
