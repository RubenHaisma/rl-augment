"""Smoke + invariant tests. Everything here is CPU-only and deterministic.

The load-bearing invariant — the equivalent of rl-studio's "GRPO learns" assertion
— is ``test_search_beats_no_aug_on_val``: the search must improve held-out accuracy
over no augmentation on the split it optimises. We deliberately do NOT assert a
test-split win, because the honest finding (see the README) is that the small-data
val gain only partly transfers — asserting otherwise would launder the very thing
this repo is rigorous about.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from rl_augment.cli import app
from rl_augment.lib.augment import N_OPS, OP_NAMES, Policy
from rl_augment.lib.config import AugConfig
from rl_augment.lib.data import load_digits_starved
from rl_augment.lib.reward import (
    evaluate_transform,
    identity_transform,
    make_reward,
    randaugment_transform,
)
from rl_augment.lib.search import SearchConfig, search

runner = CliRunner()

SMOKE = SearchConfig(steps=8, group_size=8, lr=0.5, seed=0, eval_seed=12345)


@pytest.fixture
def data():
    return load_digits_starved(n_train=80, n_val=300, seed=0)


# --- the load-bearing invariants --------------------------------------------
def test_search_beats_no_aug_on_val(data):
    result = search(make_reward(data, k_aug=3, proxy="knn"), SMOKE)
    assert result.lift > 0.01, f"search did not beat no-aug on val (lift={result.lift})"


def test_search_at_least_matches_random_search(data):
    result = search(make_reward(data, k_aug=3, proxy="knn"), SMOKE)
    rand = evaluate_transform(data, randaugment_transform(2), k_aug=3, seed=12345, proxy="knn")
    assert result.best_reward >= rand, "targeted search lost to blind random augmentation"


def test_search_downweights_flip_for_digits(data):
    """flip_h turns digits into invalid digits — a good search learns to avoid it."""
    result = search(make_reward(data, k_aug=3, proxy="knn"), SMOKE)
    median = float(np.median(list(result.include_probs.values())))
    assert result.include_probs["flip_h"] < median


def test_search_is_deterministic(data):
    a = search(make_reward(data, k_aug=3, proxy="knn"), SMOKE)
    b = search(make_reward(data, k_aug=3, proxy="knn"), SMOKE)
    assert a.best_reward == b.best_reward and a.history == b.history


def test_empty_policy_equals_no_aug(data):
    """The baseline reward (empty policy) must equal an explicit identity transform."""
    empty = Policy(np.zeros(N_OPS, bool), np.zeros(N_OPS, int))
    via_policy = evaluate_transform(data, empty.apply, k_aug=3, seed=12345, proxy="knn")
    via_identity = evaluate_transform(data, identity_transform(), k_aug=3, seed=12345, proxy="knn")
    assert via_policy == via_identity


# --- augmentation + policy mechanics ----------------------------------------
def test_ops_preserve_shape(data):
    img = data.x_train[0]
    rng = np.random.default_rng(0)
    pol = Policy(np.ones(N_OPS, bool), np.full(N_OPS, 2))
    out = pol.apply(img, rng)
    assert out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0 + 1e-9


def test_policy_roundtrip():
    inc = np.array([i % 2 == 0 for i in range(N_OPS)])
    mb = np.arange(N_OPS) % 5
    pol = Policy(inc, mb)
    back = Policy.from_dict(pol.to_dict())
    assert list(back.include) == list(inc)
    assert [OP_NAMES[o] for o in range(N_OPS) if back.include[o]] == [
        OP_NAMES[o] for o in range(N_OPS) if inc[o]
    ]


# --- CLI contract -----------------------------------------------------------
def test_doctor_json_ok():
    res = runner.invoke(app, ["doctor", "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True and payload["checks"]["deps_ok"] is True


def test_version_json():
    res = runner.invoke(app, ["version", "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout.strip())["version"]


def test_search_dry_run_no_spend(tmp_path):
    res = runner.invoke(app, ["search", "configs/digits-search.yaml", "--dry-run", "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["ok"] and payload["dispatch"] == "in-process"


def test_search_cli_writes_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    res = runner.invoke(
        app, ["search", "configs/digits-smoke.yaml", "--out", str(tmp_path), "--json"]
    )
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["metrics"]["lift_over_no_aug"] > 0.0
    assert (tmp_path / "digits-smoke" / "policy.json").is_file()


def test_cnn_dry_run_shows_plan_without_gpu():
    """The cnn plan must surface without torch/modal installed (pure inspection)."""
    res = runner.invoke(app, ["search", "configs/cifar-search.yaml", "--dry-run", "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["backend"] == "cnn" and payload["model"] == "smallcnn"
    assert payload["compute"] == "modal" and "modal run" in payload["would_run"]


def test_cnn_local_requires_gpu_extra(tmp_path):
    """compute: local without the gpu extra must fail cleanly, non-zero."""
    cfg = tmp_path / "local.yaml"
    cfg.write_text("name: x\nbackend: cnn\ncompute: local\n")
    res = runner.invoke(app, ["search", str(cfg), "--json"])
    assert res.exit_code != 0
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False and "gpu extra" in payload["error"]


def test_unknown_backend_rejected():
    res = runner.invoke(
        app, ["search", "configs/digits-search.yaml", "--backend", "verl", "--json"]
    )
    assert res.exit_code != 0


def test_unknown_compute_rejected(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("name: x\nbackend: cnn\ncompute: rentahat\n")
    res = runner.invoke(app, ["search", str(cfg), "--json"])
    assert res.exit_code != 0


def test_config_validation_rejects_tiny_group(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("name: x\ngroup_size: 1\n")
    with pytest.raises(Exception):  # noqa: B017 - CliError surfaces via from_yaml
        AugConfig.from_yaml(str(cfg)).to_search_config()
