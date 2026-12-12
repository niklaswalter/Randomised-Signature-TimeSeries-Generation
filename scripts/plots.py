"""Rebuild the paper's figures from the tensors a run logged to MLflow.

Every evaluator stores the paths it scored under the run's ``paths`` artifact, so a
figure and the table row beside it come from the same trained generator rather than
from a fresh sample.

    unconditional runs   paths/{test,fake}.pt
    conditional runs     paths/{past_test,future_test,fake_test}.pt

The figures fix the configuration the captions quote: the proposed pair, which is the
(conditional) NeuralSDE generator with the (conditional) RS-W1 discriminator, at
N = 80 and seed 0, with the autoregressive panels at varphi_1 = 0.1 and the Brownian
ones at mu = 0.

    python scripts/plots.py                      # every figure, into plots/
    python scripts/plots.py --only bm_uncond     # one of them
    python scripts/plots.py --experiment my-run  # a different MLflow experiment

Produce the runs first, with the figure cells of each table's config:

    python scripts/run.py table1_bm
    python scripts/run.py table5_cond_bm,figure_cells
"""
import argparse
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

import mlflow

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plotstyle import (GENERATED, GENERATED_SOFT, REAL, REAL_DARK, SIZE_KDE,
                       SIZE_PATHS, finish, save)

#: the cell every figure is drawn from; see the module docstring
N = 80
SEED = 0


def select(client, experiment, want):
    """The most recent finished run of `experiment` whose params match `want`."""
    e = client.get_experiment_by_name(experiment)
    if e is None:
        raise SystemExit(f"no MLflow experiment named {experiment!r} under "
                         f"{mlflow.get_tracking_uri()}")
    hits = [r for r in client.search_runs([e.experiment_id], max_results=5000)
            if r.info.status == "FINISHED"
            and all(str(r.data.params.get(k)) == str(v) for k, v in want.items())]
    if not hits:
        raise SystemExit(f"no finished run in {experiment!r} with {want}")
    run = max(hits, key=lambda r: r.info.start_time)
    if len(hits) > 1:
        print(f"    {len(hits)} runs match, taking the most recent")
    return run


def load_paths(client, run, names):
    """The named tensors of a run's ``paths`` artifact.

    An mlruns tree copied off the machine that wrote it keeps the absolute artifact
    paths of that machine, so MLflow's own download fails on it. The run directory
    beside the tracking URI still holds the files, so fall back to reading it.
    """
    try:
        d = client.download_artifacts(run.info.run_id, "paths")
    except Exception:
        root = mlflow.get_tracking_uri()
        root = root[7:] if root.startswith("file://") else root
        d = pathlib.Path(root) / run.info.experiment_id / run.info.run_id / "artifacts" / "paths"
        if not d.is_dir():
            raise SystemExit(f"run {run.info.run_id[:8]} has no readable paths artifact")
    return [torch.load(os.path.join(d, f"{n}.pt"), map_location="cpu") for n in names]


def uncond(client, experiment, data_id, **extra):
    want = {"data.id": data_id, "generator.id": "NeuralSDE", "discriminator.id": "RSigW1",
            "rsigw1.reservoir_dim_metric": N, "seed": SEED, **extra}
    run = select(client, experiment, want)
    print(f"    run {run.info.run_id[:8]}  zero_pad={run.data.params.get('rsigw1.zero_pad')}")
    return load_paths(client, run, ("test", "fake"))


def cond(client, experiment, data_id):
    want = {"data.id": data_id, "generator.id": "ConditionalNeuralSDE",
            "discriminator.id": "RSigCW1", "rsigcw1.reservoir_dim_metric": N, "seed": SEED}
    run = select(client, experiment, want)
    print(f"    run {run.info.run_id[:8]}  zero_pad={run.data.params.get('rsigcw1.zero_pad')}")
    arrays = load_paths(client, run, ("past_test", "future_test", "fake_test"))
    return [a.squeeze(-1).numpy() for a in arrays]


# --- the figures ---------------------------------------------------------------------

def fig_bm_uncond(client, experiment, out):
    """Figure 1: fifty real against fifty generated Brownian paths."""
    test, fake = uncond(client, experiment, "BM", **{"bm.drift": 0.0})
    fig, ax = plt.subplots(figsize=SIZE_PATHS)
    n = min(50, test.shape[0], fake.shape[0])
    for i in range(n):
        ax.plot(fake[i].numpy(), color=GENERATED, lw=0.7, alpha=0.7,
                label="Generated paths" if i == 0 else None)
    for i in range(n):
        ax.plot(test[i].numpy(), color=REAL, lw=0.7, alpha=0.75,
                label="Real paths" if i == 0 else None)
    finish(ax, title="Real and generated Brownian motion paths",
           xlabel="Time", ylabel="Value")
    save(fig, out / "paths_bm_uncond.pdf")


def fig_ar_kde(client, experiment, out):
    """Figure 5: the AR(1) marginal at the first and the last time step.

    Index 0 is skipped on purpose: every simulated path starts at 0, so the real
    marginal there is a point mass and its kernel density estimate is empty.
    """
    test, fake = uncond(client, experiment, "AR", **{"ar.phi": 0.1})
    for t, name in ((1, "kde_comp_t1_AR.pdf"), (test.shape[1] - 1, "kde_comp_t10_AR.pdf")):
        fig, ax = plt.subplots(figsize=SIZE_KDE)
        sns.kdeplot(test[:, t, 0].numpy(), ax=ax, label="Test set", color=REAL, lw=1.8)
        sns.kdeplot(fake[:, t, 0].numpy(), ax=ax, label="Generated", color=GENERATED, lw=1.8)
        finish(ax, title=f"KDE of the test and generated data of AR(1) paths at time t = {t + 1}",
               xlabel="values", ylabel="Density", title_size=10)
        save(fig, out / name)


def fig_real_kde(client, experiment, out, data_id, name, label):
    """Figures 6 and 7: the log-return marginal, pooled over time."""
    test, fake = uncond(client, experiment, data_id)
    fig, ax = plt.subplots(figsize=SIZE_KDE)
    sns.kdeplot(test.reshape(-1).numpy(), ax=ax, label="Test set", color=REAL, lw=1.8)
    sns.kdeplot(fake.reshape(-1).numpy(), ax=ax, label="Generated", color=GENERATED, lw=1.8)
    finish(ax, title=f"KDE of the test and generated data of {label} log-returns",
           xlabel="std. log-returns", ylabel="Density", title_size=10)
    save(fig, out / name)


def fig_cond(client, experiment, out, data_id, name, title, mode, past=0, draws=50):
    """Figures 2 to 4: generated futures fanning out from one conditioning past.

    `mode` says how the stored arrays become paths, and getting it wrong is silently
    wrong rather than an error. "levels" is for data that is already a path (BM, which
    get_data builds as a level process); "cumulate" is for log-returns (SPY, FOREX),
    which are summed into a log-price path anchored at the past's endpoint so that the
    fan leaves the conditioning path.
    """
    past_a, future_a, fake_a = cond(client, experiment, data_id)
    n_pasts, p = past_a.shape
    q = future_a.shape[1]
    per_past = fake_a.shape[0] // n_pasts     # fake_test is past-major
    if not 0 <= past < n_pasts:
        raise SystemExit(f"--past must be in [0, {n_pasts})")

    x_p, x_f = past_a[past], future_a[past]
    block = fake_a[past * per_past:(past + 1) * per_past]
    rng = np.random.default_rng(0)
    sel = block[rng.choice(len(block), min(draws, len(block)), replace=False)]

    if mode == "levels":
        t_past, t_fut = np.arange(1, p + 1), np.arange(p, p + q + 1)
        join = lambda r: np.concatenate([[x_p[-1]], r])
        gen, real_f, real_p = np.stack([join(r) for r in sel]), join(x_f), x_p
        ylabel = "Value"
    else:
        lv_p = np.concatenate([[0.0], np.cumsum(x_p)])
        t_past, t_fut = np.arange(0, p + 1), np.arange(p, p + q + 1)
        join = lambda r: np.concatenate([[lv_p[-1]], lv_p[-1] + np.cumsum(r)])
        gen, real_f, real_p = np.stack([join(r) for r in sel]), join(x_f), lv_p
        ylabel = "Cumulative log-return"

    fig, ax = plt.subplots(figsize=SIZE_PATHS)
    for i, g in enumerate(gen):
        ax.plot(t_fut, g, color=GENERATED_SOFT, lw=0.7, alpha=0.55,
                label="Generated paths" if i == 0 else None)
    ax.plot(t_past, real_p, color=REAL_DARK, lw=2.2, label="Conditional path")
    ax.plot(t_fut, real_f, color=REAL_DARK, lw=2.2, ls="--", label="Actual future")
    ax.axvline(p, color="0.45", lw=0.8, ls=":")
    finish(ax, title=title, xlabel="Time", ylabel=ylabel)
    save(fig, out / name)


FIGURES = {
    "bm_uncond": fig_bm_uncond,
    "ar_kde": fig_ar_kde,
    "sp500_kde": lambda c, e, o: fig_real_kde(c, e, o, "SP500", "kde_comp_sp500.pdf", "S&P 500"),
    "forex_kde": lambda c, e, o: fig_real_kde(c, e, o, "FOREX", "kde_comp_forex.pdf", "FOREX EUR/USD"),
    "bm_cond": lambda c, e, o: fig_cond(c, e, o, "BM", "paths_bm_cond.pdf",
                                        "Generated BM paths conditioned on past path", "levels"),
    "sp500_cond": lambda c, e, o: fig_cond(c, e, o, "SP500", "paths_sp500_cond.pdf",
                                           "Generated S&P 500 paths conditioned on past path", "cumulate"),
    "forex_cond": lambda c, e, o: fig_cond(c, e, o, "FOREX", "paths_forex_cond.pdf",
                                           "Generated FOREX EUR/USD paths conditioned on past path", "cumulate"),
}


def main():
    from rsig_wgan.config import load_config

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default=None,
                    help="MLflow experiment holding the runs (default: the one in config.yml)")
    ap.add_argument("--out", default="plots", help="output directory (default plots/)")
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES),
                    help="build only these figures")
    args = ap.parse_args()

    base = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", base.mlflow.tracking_uri))
    experiment = args.experiment or base.mlflow.experiment_name
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = mlflow.tracking.MlflowClient()

    print(f"experiment {experiment!r} at {mlflow.get_tracking_uri()} -> {out}/")
    for name in args.only:
        print(f"  {name}")
        FIGURES[name](client, experiment, out)
    for f in sorted(out.glob("*.pdf")):
        print(f"  wrote {f} ({f.stat().st_size} B)")


if __name__ == "__main__":
    main()
