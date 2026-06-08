"""The verifiable reward: held-out classifier accuracy under an augmentation.

A transform (``policy.apply`` for the search, or a fixed RandAugment/TrivialAugment
strategy for the baselines) expands the starved training set with ``k_aug``
augmented copies per image; a small, seeded proxy classifier is trained on
original+augmented data and scored on the **clean** held-out split. That accuracy
is the reward — deterministic given the seed, no learned reward model.

The proxy is small on purpose: the search trains hundreds of them, and the point
is the *relative* lift from augmentation, not a state-of-the-art classifier.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from rl_augment.lib.augment import MAG_BINS, N_OPS, OP_NAMES, OPS
from rl_augment.lib.data import Dataset

Transform = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def make_proxy(name: str, seed: int):
    """A small, deterministic classifier. KNN benefits most directly from extra
    (augmented) labelled points, which keeps the reward signal clean and fast."""
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=3)
    if name == "svc":
        return SVC(C=5.0, gamma="scale", random_state=seed)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=seed)
    raise ValueError(f"unknown proxy '{name}' (knn|svc|mlp)")


def _augmented_matrix(
    data: Dataset, transform: Transform, k_aug: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Originals + ``k_aug`` augmented copies per image, flattened to feature rows."""
    feats = [data.x_train.reshape(len(data.x_train), -1)]
    labels = [data.y_train]
    for _ in range(k_aug):
        aug = np.stack([transform(img, rng) for img in data.x_train])
        feats.append(aug.reshape(len(aug), -1))
        labels.append(data.y_train)
    return np.concatenate(feats), np.concatenate(labels)


def evaluate_transform(
    data: Dataset,
    transform: Transform,
    *,
    k_aug: int = 3,
    seed: int = 0,
    proxy: str = "knn",
) -> float:
    """Train the proxy on augmented data, return clean held-out val accuracy."""
    rng = np.random.default_rng(seed)
    x, y = _augmented_matrix(data, transform, k_aug, rng)
    clf = make_proxy(proxy, seed)
    clf.fit(x, y)
    preds = clf.predict(data.x_val.reshape(len(data.x_val), -1))
    return float((preds == data.y_val).mean())


def make_reward(data: Dataset, *, k_aug: int = 3, proxy: str = "knn"):
    """A ``reward_fn(policy, seed)`` the search can call. The empty policy yields
    the no-augmentation baseline for free (it applies nothing)."""

    def reward_fn(policy, seed: int) -> float:
        return evaluate_transform(data, policy.apply, k_aug=k_aug, seed=seed, proxy=proxy)

    return reward_fn


# --- Fixed cheap-search baselines (the honest comparison) --------------------
def randaugment_transform(n_ops: int = 2) -> Transform:
    """RandAugment: apply ``n_ops`` uniformly-random ops at a random magnitude."""

    def transform(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = img
        for o in rng.choice(N_OPS, size=n_ops, replace=False):
            mag = MAG_BINS[int(rng.integers(0, len(MAG_BINS)))]
            out = OPS[OP_NAMES[o]](out, mag, rng)
        return out

    return transform


def trivialaugment_transform() -> Transform:
    """TrivialAugment: one uniformly-random op at one uniformly-random magnitude."""

    def transform(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        o = int(rng.integers(0, N_OPS))
        mag = MAG_BINS[int(rng.integers(0, len(MAG_BINS)))]
        return OPS[OP_NAMES[o]](img, mag, rng)

    return transform


def identity_transform() -> Transform:
    def transform(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return img

    return transform
