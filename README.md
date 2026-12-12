# Universal randomised signatures for generative time series modelling

Code for the paper *Universal randomised signatures for generative time series
modelling* by Francesca Biagini, Lukas Gonon and Niklas Walter.

The package trains a generator against a randomised-signature Wasserstein-1
discriminator (RS-$W_1$), unconditionally and conditionally on a past path, and
evaluates it against a path-signature baseline (Sig-$W_1$).

## Install

```
pip install -e .
```

or, with conda:

```
conda env create -f environment.yml
conda activate rsg
```

`environment.yml` supplies the interpreter and installs the package from
`pyproject.toml`, so the dependencies are defined in one place only.

The Sig-$W_1$ baselines additionally need `signatory`, which has to be built against the
installed `torch` version and is therefore optional:

```
pip install -e ".[signature]"
```

## Reproducing the paper

One config per table lives in `rsig_wgan/config/experiments`, each a set of overrides on
top of `rsig_wgan/config/config.yml`. See that directory's README for the table-to-file
map and for what the `sweep` block means.

Train every cell of a table, aggregate it and draw the figures:

```
python scripts/run.py table1_bm
python scripts/stats.py results/table1_bm.jsonl
python scripts/plots.py
```

`run.py` appends one line per cell to a JSONL file and skips cells already in it, so an
interrupted sweep resumes. `stats.py` turns that file into the table and the paired
comparison between the two discriminators. `plots.py` rebuilds the figures from the path
tensors each run logs to MLflow, so a figure and the table row beside it come from the
same trained generator.

A single run, without the sweep:

```
python -m rsig_wgan.main --config table1_bm
```

## Layout

```
rsig_wgan/
  main.py                 one training run, from a config
  config/                 base config and one experiment config per table
  data/                   datasets and scaling, including the two real series
  generator_models/       LSTM, neural SDE and conditional neural SDE generators
  discriminator_models/   RS-W1 and Sig-W1, unconditional and conditional
  evaluator/              test metrics and MLflow logging
  utils/                  randomised signature, path signature and sampling
scripts/
  run.py                  run every cell of an experiment config
  stats.py                aggregate the cells into a table and the paired tests
  plots.py                rebuild the paper's figures from the logged tensors
  plotstyle.py            the shared matplotlib look
```

## Data

`rsig_wgan/data` ships both real series, so the results can be reproduced without a
download.

`spy_2005-01-01_2023-10-31.csv` holds dividend-adjusted SPY daily closes. It is a cache:
delete it and `yfinance` fetches the series again.

`EURUSD1.csv` holds 100,000 one-minute EUR/USD bars, which is the export limit of the
source and the reason the series covers 2023-10-31 to 2024-02-07. The original download
page no longer serves this data, so the file is the only route to it.
