"""rl-augment — the binary. One Typer app, one subcommand per capability.

House rules (enforced in CI):
- every command takes ``--json``
- exit codes are load-bearing (0 ok, non-zero failure)
- no command writes state outside MLflow + ./artifacts + ./results
"""

from __future__ import annotations

import typer

from rl_augment import __version__
from rl_augment.commands.baselines import baselines
from rl_augment.commands.doctor import doctor
from rl_augment.commands.eval import eval
from rl_augment.commands.sample import sample
from rl_augment.commands.search import search

app = typer.Typer(
    name="rl-augment",
    help="Learn an image-augmentation policy with RL (the GRPO trick), then prove it beat "
    "RandAugment. CLI-first, --json everywhere, tracked in MLflow.",
    no_args_is_help=True,
    add_completion=False,
)

app.command()(doctor)
app.command()(search)
app.command()(baselines)
app.command()(eval)
app.command()(sample)


@app.command()
def version(json_out: bool = typer.Option(False, "--json")) -> None:
    """Print the rl-augment version."""
    if json_out:
        typer.echo(f'{{"version": "{__version__}"}}')
    else:
        typer.echo(__version__)


if __name__ == "__main__":
    app()
