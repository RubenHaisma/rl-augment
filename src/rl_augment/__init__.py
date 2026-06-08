"""rl_augment — learn an image-augmentation policy with RL, then prove it was worth it.

CLI-first, in the house style of ``ml-pipeline-template`` / ``rl-studio``: ``--json``
on every command, load-bearing exit codes, MLflow as the single source of truth,
marimo (not Jupyter) for exploration.

The core idea sits at the RL × computer-vision intersection: a group-relative
policy gradient (the GRPO trick — no value network) searches *which augmentations
to apply, and how strongly*, scored by held-out classifier accuracy (a verifiable
reward, no learned reward model). It then honestly benchmarks the searched policy
against RandAugment and TrivialAugment — because the interesting question is not
"does augmentation help" but "was searching for it worth it".

Two engines share one search loop:

* a **verified** scikit-learn path (digits, runs on CPU, in CI, in seconds — and
  demonstrably beats no-augmentation), and
* a **real** CNN path (CIFAR-10 + a small conv net, on a rented Modal GPU),
  wired and honestly marked.
"""

__version__ = "0.1.0"
