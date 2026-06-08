"""``rl-augment sample <config> --n K`` — see what the found policy actually does.

The qualitative counterpart to ``eval``: render K originals next to their augmented
versions under the searched policy, as a montage PNG, so you can eyeball that the
augmentations are sensible (small rotations/shifts) and not destructive.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from rl_augment.lib.augment import Policy
from rl_augment.lib.config import AugConfig
from rl_augment.lib.data import load_digits_starved
from rl_augment.output import CliError, emit, fail


def _montage(originals: np.ndarray, augmented: np.ndarray, scale: int = 16):
    """Two rows (original / augmented), one column per example, upscaled."""
    from PIL import Image

    def to_img(arr: np.ndarray) -> Image.Image:
        a = np.clip(arr, 0.0, 1.0)
        mode = "L" if a.ndim == 2 else "RGB"
        img = Image.fromarray((a * 255).astype("uint8"), mode=mode)
        return img.resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST)

    cols = len(originals)
    cell = originals[0].shape[0] * scale
    canvas = Image.new("RGB", (cols * cell, 2 * cell), "white")
    for c in range(cols):
        canvas.paste(to_img(originals[c]).convert("RGB"), (c * cell, 0))
        canvas.paste(to_img(augmented[c]).convert("RGB"), (c * cell, cell))
    return canvas


def sample(
    config: str = typer.Argument(..., help="path to the search config yaml"),
    n: int = typer.Option(8, "--n", help="number of examples to render"),
    out: str = typer.Option("artifacts", "--out", help="artifacts root"),
    seed: int = typer.Option(0, "--seed", help="augmentation seed"),
    json_out: bool = typer.Option(False, "--json", help="machine-readable output"),
) -> None:
    try:
        if n < 1:
            raise CliError(f"--n must be >= 1, got {n}")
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

    n = min(n, len(data.x_train))
    rng = np.random.default_rng(seed)
    originals = data.x_train[:n]
    augmented = np.stack([policy.apply(img, rng) for img in originals])

    out_dir = Path(out) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = out_dir / "samples.png"
    try:
        _montage(originals, augmented).save(image_path)
        saved = str(image_path)
    except ModuleNotFoundError:  # pragma: no cover - pillow is a core dep
        saved = None

    payload = {
        "ok": True,
        "name": cfg.name,
        "n": n,
        "policy_ops": [o["op"] for o in policy.to_dict()["ops"]],
        "labels": [int(y) for y in data.y_train[:n]],
        "montage_path": saved,
    }
    human = (
        f"[green]sampled[/green] {n} from {cfg.name}\n"
        f"  policy ops: {payload['policy_ops']}\n"
        f"  montage (original / augmented) -> {saved}"
    )
    emit(payload, json_out=json_out, human=human)
