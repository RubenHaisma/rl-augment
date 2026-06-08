"""Reward curve — does the augmentation search actually climb?

Reads the per-step metric series logged by `rl-augment search` and shows mean
reward and best-so-far over the search. Marimo, not Jupyter: plain Python that
diffs, greps, and edits like source.

Run with: marimo edit notebooks/01_reward_curve.py
"""

import marimo

__generated_with = "0.8.0"
app = marimo.App(width="medium")


@app.cell
def __():
    import marimo as mo

    return (mo,)


@app.cell
def __(mo):
    mo.md(
        """
        # Augmentation-search reward curve
        Mean held-out accuracy per step and the best policy found so far, pulled
        from the MLflow run logged by `rl-augment search`. A rising curve is the
        proof the group-relative policy gradient is climbing — but remember the
        honest caveat (see the README): the val gain only partly transfers to test.
        """
    )
    return


@app.cell
def __():
    import os

    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    client = mlflow.tracking.MlflowClient()
    runs = mlflow.search_runs(search_all_experiments=True, order_by=["start_time DESC"])
    return client, mlflow, runs


@app.cell
def __(mo, runs):
    if runs.empty:
        out = mo.md("_No runs yet — run `rl-augment search configs/digits-search.yaml` first._")
        latest_run_id = None
    else:
        latest_run_id = runs.iloc[0]["run_id"]
        out = mo.md(f"Latest run: `{latest_run_id}`")
    out
    return (latest_run_id,)


@app.cell
def __(client, latest_run_id, mo):
    if latest_run_id is None:
        chart = mo.md("")
    else:
        mean_r = client.get_metric_history(latest_run_id, "mean_reward")
        best = client.get_metric_history(latest_run_id, "best_so_far")
        steps = [m.step for m in mean_r]
        mvals = [m.value for m in mean_r]
        bvals = [m.value for m in best]
        rows = "\n".join(
            f"| {s} | {mv:.3f} | {bv:.3f} |"
            for s, mv, bv in list(zip(steps, mvals, bvals))[:: max(1, len(steps) // 20)]
        )
        chart = mo.md(
            "| step | mean_reward | best_so_far |\n|---|---|---|\n"
            + rows
            + f"\n\n**best policy held-out acc:** {bvals[-1]:.3f}"
        )
    chart
    return


if __name__ == "__main__":
    app.run()
