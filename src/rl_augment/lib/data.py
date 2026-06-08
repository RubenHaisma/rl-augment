"""Datasets for the search. The verified path uses scikit-learn's bundled
``digits`` (no download, fully offline → CI-friendly), deliberately **starved**
to a small training set so augmentation has real work to do.

A held-out ``val`` split scores the search; a separate ``test`` split is only
touched by ``rl-augment eval`` for the final honest number. All splits are clean
(never augmented) so accuracy can't be gamed by matching train/test augmentation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits


@dataclass
class Dataset:
    x_train: np.ndarray  # (n, H, W) float in [0, 1]
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    name: str

    @property
    def image_shape(self) -> tuple[int, ...]:
        return self.x_train.shape[1:]

    @property
    def n_classes(self) -> int:
        return int(len(np.unique(self.y_train)))


def load_digits_starved(n_train: int = 80, n_val: int = 300, seed: int = 0) -> Dataset:
    """sklearn digits (1797 × 8×8), normalised to [0, 1], split train/val/test.

    ``n_train`` is intentionally tiny: with few examples a small classifier is
    data-starved and augmentation that respects digit structure (small rotations,
    shifts, zoom) genuinely lifts held-out accuracy. The remainder splits into
    ``val`` (scores the search) and ``test`` (final eval only).
    """
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float64)  # (1797, 8, 8) → [0, 1]
    labels = digits.target.astype(int)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(images))
    images, labels = images[order], labels[order]

    tr = slice(0, n_train)
    va = slice(n_train, n_train + n_val)
    te = slice(n_train + n_val, None)
    return Dataset(
        x_train=images[tr],
        y_train=labels[tr],
        x_val=images[va],
        y_val=labels[va],
        x_test=images[te],
        y_test=labels[te],
        name="digits",
    )
