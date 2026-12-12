"""Run the cells of an experiment config."""

import argparse, itertools, json, time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from rsig_wgan.config import load_config
from rsig_wgan.data import get_data
from rsig_wgan.main import (CONDITIONAL_DISCRIMINATORS, get_evaluator, get_generator,
                            get_training, sample_reservoir_matrices, set_seed)

#: `N` sets the discriminator and generator reservoir dimensions together; see experiments/README.
DIM_KEYS = {False: ("rsigw1.reservoir_dim_metric", "neural_sde.reservoir_dim_gen"),
            True: ("rsigcw1.reservoir_dim_metric", "cond_neural_sde.reservoir_dim_gen")}


def cells(config):
    """The sweep block expanded into one override dict per cell."""
    sweep = {k: v for k, v in OmegaConf.to_container(config.get("sweep", {})).items()}
    seeds = sweep.pop("seeds", [config.seed])
    axes = {k: v for k, v in sweep.items() if isinstance(v, list)}
    seen = {}
    for seed, values in itertools.product(seeds, itertools.product(*axes.values())):
        cell = dict(zip(axes, values), seed=seed)
        # a signature discriminator has no reservoir, so it is run once at the default N
        if not str(cell.get("discriminator.id", "RSig")).startswith("RSig"):
            cell.pop("N", None)
        seen.setdefault(json.dumps(cell, sort_keys=True), cell)
    return list(seen.values())


def apply(config, cell):
    c = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    c.seed = cell["seed"]
    for key, value in cell.items():
        if key == "seed":
            continue
        if key == "N":
            for k in DIM_KEYS[c.discriminator.id in CONDITIONAL_DISCRIMINATORS]:
                OmegaConf.update(c, k, value)
        else:
            OmegaConf.update(c, key, value)
    return c


def run(c, device):
    set_seed(c.seed)
    data, (train, val, test) = get_data(c)
    matrices = sample_reservoir_matrices(c, device)
    generator = get_generator(c, device, *matrices)
    training = get_training(c, generator, train, val, device, *matrices)
    training.fit()
    ev = get_evaluator(c, training, train, test, data.scaler, device)
    ev.log_to_mlflow()
    cov = getattr(ev, "corr_test_error", None)

    out = dict(train_metric=float(ev.train_error),
               test_metric=float(ev.test_error),
               cov_metric=float(cov if cov is not None else ev.cov_test_error),
               acf_metric=float(ev.acf_test_error),
               kurtosis_error=float(ev.kurtosis_error),
               acf_abs_metric=float(ev.acf_abs_test_error))
    # the conditional evaluator alone reports the regression diagnostic of eq. (38)
    for name, attr in (("regression_r2", "regression_r2_test"),):
        v = getattr(ev, attr, None)
        if v is not None:
            out[name] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", help="experiment config, or several comma-separated")
    ap.add_argument("--out", default=None, help="jsonl to append to (default results/<config>.jsonl)")
    ap.add_argument("--dry-run", action="store_true", help="list the cells and stop")
    args = ap.parse_args()

    config = load_config(args.config)
    out = Path(args.out or f"results/{args.config.replace(',', '_')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.dumps(json.loads(l)["cell"], sort_keys=True) for l in out.read_text().splitlines()} \
        if out.exists() else set()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    todo = [cell for cell in cells(config) if json.dumps(cell, sort_keys=True) not in done]
    print(f"{len(todo)} cells to run, {len(done)} already in {out}")
    if args.dry_run:
        return print("\n".join(json.dumps(c, sort_keys=True) for c in todo))

    for i, cell in enumerate(todo, 1):
        t0 = time.perf_counter()
        print(f"[{i}/{len(todo)}] {json.dumps(cell, sort_keys=True)}", flush=True)
        record = run(apply(config, cell), device)
        record.update(cell=cell, table=config.experiment.table, secs=round(time.perf_counter() - t0, 1))
        with out.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        print(f"      {record['secs'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
