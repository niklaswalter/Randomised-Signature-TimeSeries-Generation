# Experiment configs

One file per table of the paper. Each is a set of overrides merged on top of
`../config.yml`, so it lists only what that experiment changes; everything not
mentioned (learning rate, gradient steps, activation, train/validation/test
ratios) comes from the base config and is shared by all experiments.

| File | Paper table | Experiment |
|---|---|---|
| `table1_bm.yml` | 1 | Brownian motion, unconditional |
| `table2_ar.yml` | 2 | AR(1), unconditional |
| `table3_sp500.yml` | 3 | SPY daily log-returns, unconditional |
| `table4_forex.yml` | 4 | FOREX EUR/USD, unconditional |
| `table5_cond_bm.yml` | 5 | Brownian motion, conditional |
| `table6_cond_sp500.yml` | 6 | SPY daily log-returns, conditional |
| `table7_cond_forex.yml` | 7 | FOREX EUR/USD, conditional |
| `table11_zeropad.yml` | 11 (Appendix D) | Unpadded counterpart of Tables 1-4 |
| `figure_cells.yml` | Figures 2-4 | The single conditional cell each figure is drawn from |

Tables 8-10 are the hyperparameter tables; they report the settings these files
and `../config.yml` carry rather than an experiment of their own.

## Running one

```
python -m rsig_wgan.main --config table1_bm
```

or, equivalently, `RSIG_CONFIG=table1_bm python -m rsig_wgan.main`, which is
how the per-cell runners pick an experiment up without a code change. The
argument may also be a path to a file outside this directory.

`scripts/run.py` runs every cell of a config, expanding the `sweep` block below
and skipping cells already in its output file, and `scripts/stats.py` turns that
output into the table and the paired comparison:

```
python scripts/run.py table1_bm
python scripts/stats.py results/table1_bm.jsonl
```

Several configs may be given at once, comma-separated, and are merged left to
right. This is how Table 11 is run: it carries only the `zero_pad` flip, so it
is layered onto whichever of Tables 1-4 it is repeating.

```
python -m rsig_wgan.main --config table3_sp500,table11_zeropad
```

`figure_cells.yml` is layered the same way. It narrows a conditional table to
the one cell its figure shows, so that the figure and the table row come from
the same trained generator:

```
python scripts/run.py table5_cond_bm,figure_cells
python scripts/plots.py --only bm_cond
```

## The `sweep` block

`sweep` is documentation, not input: it records the axes a table varies and the
seeds it averages over, so that a reader can see at a glance how many runs a
table summarises. The model code ignores it. The scalar value written next to a
swept key elsewhere in the file is the first point of that sweep, so that the
file on its own is a complete, runnable configuration.

Where a sweep lists `N`, that single number sets two keys at once, the
randomised signature dimension of the discriminator and the reservoir dimension
of the generator. Under `others.same_matrices` the generator reuses the
discriminator's reservoir matrices, so the two must agree; `main.py` raises if
they do not.

## Padding

`zero_pad` selects the padded features of eq. (3.25) in place of the terminal
difference `Delta RS_T`. Only with the padding does Corollary 3.13 cover an
arbitrary continuous function of the datastream: `Delta RS_T` is structurally
affine in the final observation, for every choice of the random weights.

Three blocks carry the flag, and all three are on: `rsigw1` for the
unconditional metric, `rsigcw1` for the conditional metric and its regression,
and `cond_neural_sde` for the generator's encoding of the conditioning past.
Table 11 is Tables 1-4 run with `rsigw1.zero_pad` off.

The flag is read only by the randomised signature. The Sig-W1 and C-Sig-W1
cells are built on the path signature and are unaffected by it.
