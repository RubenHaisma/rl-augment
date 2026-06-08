"""Run the ``cnn`` backend on a rented Modal GPU — a thin wrapper over the shared
search engine in ``rl_augment.lib.cnn_runner``.

The augmentation-policy search loop lives in ``rl_augment.lib.search`` and the CNN
reward in ``rl_augment.lib.cnn_runner``, so local and Modal compute run *identical*
code. This file only does the Modal-specific bits: build a GPU container, mount the
package, route the dataset/torch caches to a volume, and hand the config to the
runner.

Auth is machine-level (``~/.modal.toml``); no key in ``.env``. Launch via the CLI:

    rl-augment search configs/cifar-search.yaml --json     # backend: cnn, compute: modal

or directly:

    uv run modal run scripts/modal_cnn.py --config configs/cifar-search.yaml
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

# GPU stack baked into the container; the local rl_augment source (the shared
# search + reward engine) is mounted in.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "torchvision>=0.18",
        "numpy>=1.26",
        "scipy>=1.11",
        "scikit-learn>=1.3",
        "pyyaml>=6.0",
    )
    .add_local_python_source("rl_augment")
)

app = modal.App("rl-augment-cnn", image=image)

GPU = os.environ.get("RL_MODAL_GPU", "A10G")  # T4 | L4 | A10G | A100 | H100
TIMEOUT_S = int(os.environ.get("RL_MODAL_TIMEOUT_S", str(60 * 60)))

volume = modal.Volume.from_name("rl-augment-cnn", create_if_missing=True)


@app.function(gpu=GPU, timeout=TIMEOUT_S, volumes={"/vol": volume})
def search_remote(cfg: dict) -> dict:
    """Route torch/dataset caches to the volume, then run the shared search."""
    os.environ.setdefault("TORCH_HOME", "/vol/torch")
    os.environ["RL_AUGMENT_CIFAR_ROOT"] = "/vol/cifar"

    from rl_augment.lib.backends import normalize
    from rl_augment.lib.cnn_runner import run_search
    from rl_augment.lib.config import AugConfig

    aug_cfg = AugConfig(**{k: v for k, v in cfg.items() if k in AugConfig.__dataclass_fields__})
    result, results_path = run_search(aug_cfg)
    volume.commit()
    return normalize(result, aug_cfg, compute="modal", results_path=results_path)


@app.local_entrypoint()
def main(config: str = "configs/cifar-search.yaml") -> None:
    import yaml

    cfg = yaml.safe_load(Path(config).read_text())
    print(f"launching augmentation search on Modal: {cfg['dataset']} / {cfg['model']} (gpu={GPU})")
    result = search_remote.remote(cfg)

    out = Path("results") / cfg.get("name", "cifar-search")
    out.mkdir(parents=True, exist_ok=True)
    (out / "modal_result.json").write_text(json.dumps(result, indent=2, default=str))
    m = result.get("metrics", {})
    print(
        f"\nbest reward {m.get('best_reward')} (no-aug {m.get('no_aug')}, "
        f"lift {m.get('lift_over_no_aug')})"
    )
    print(f"result -> {out / 'modal_result.json'}")
    if not result.get("ok"):
        raise SystemExit("search failed")
