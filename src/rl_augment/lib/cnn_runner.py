"""The ``cnn`` reward engine: a small torch CNN on CIFAR-10.

Same search loop as the verified sklearn path (:func:`rl_augment.lib.search.search`)
— only the reward changes: instead of scikit-learn held-out accuracy, the reward is
the validation accuracy of a small conv net trained for a few epochs on the
augmented subset. Identical code runs locally (``compute: local``) and on a rented
Modal GPU (``compute: modal``, via ``scripts/modal_cnn.py``).

Heavy deps (torch/torchvision) are imported inside the functions, so importing this
module never drags in torch — the sklearn path and the reward registry stay light.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rl_augment.lib.augment import Policy
from rl_augment.lib.config import AugConfig
from rl_augment.lib.search import SearchResult, search


def _load_cifar(subset: int, n_val: int, seed: int):
    """CIFAR-10 as float ``(n, 32, 32, 3)`` in [0, 1] plus int labels."""
    import os

    import torchvision

    root = os.environ.get("RL_AUGMENT_CIFAR_ROOT", "/tmp/cifar")
    train = torchvision.datasets.CIFAR10(root=root, train=True, download=True)
    images = train.data.astype("float32") / 255.0  # (50000, 32, 32, 3)
    labels = np.array(train.targets, dtype=int)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(images))[: subset + n_val]
    images, labels = images[order], labels[order]
    return (images[:subset], labels[:subset], images[subset:], labels[subset:])


def _small_cnn(n_classes: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, n_classes),
    )


def _make_reward(cfg: AugConfig):
    import torch

    x_tr, y_tr, x_va, y_va = _load_cifar(cfg.subset, cfg.n_val, cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def to_nchw(arr: np.ndarray):
        return torch.tensor(arr.transpose(0, 3, 1, 2), dtype=torch.float32, device=device)

    val_x = to_nchw(x_va)
    val_y = torch.tensor(y_va, dtype=torch.long, device=device)

    def reward_fn(policy: Policy, seed: int) -> float:
        import torch.nn.functional as F

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        feats = [x_tr] + [
            np.stack([policy.apply(im, rng) for im in x_tr]) for _ in range(cfg.k_aug)
        ]
        x = to_nchw(np.concatenate(feats))
        y = torch.tensor(np.concatenate([y_tr] * (cfg.k_aug + 1)), dtype=torch.long, device=device)

        model = _small_cnn(int(y_tr.max()) + 1).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        for _ in range(cfg.epochs):
            perm = torch.randperm(len(x), device=device)
            for i in range(0, len(x), 128):
                idx = perm[i : i + 128]
                opt.zero_grad()
                loss = F.cross_entropy(model(x[idx]), y[idx])
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(val_x).argmax(1) == val_y).float().mean().item()
        return float(acc)

    return reward_fn


def run_search(cfg: AugConfig) -> tuple[SearchResult, str]:
    """Run the augmentation-policy search with the CNN reward; persist + return."""
    reward_fn = _make_reward(cfg)
    result = search(reward_fn, cfg.to_search_config())

    out = Path("results") / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_policy": result.best_policy.to_dict(),
        "best_reward": result.best_reward,
        "baseline_reward": result.baseline_reward,
        "include_probs": result.include_probs,
        "history": result.history,
    }
    (out / "search_result.json").write_text(json.dumps(payload, indent=2))
    return result, str(out / "search_result.json")
