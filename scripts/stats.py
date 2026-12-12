"""Aggregate a run's jsonl into the paper table and the paired comparison."""

import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

#: the dimension the paper compares the discriminators at; see paired()
DEFAULT_N = 80

METRICS = ("train_metric", "cov_metric", "acf_metric")
EXTRA_METRICS = ("test_metric", "kurtosis_error", "acf_abs_metric", "marginal_w1_fake",
                 "marginal_w1_real", "regression_r2", "bm_cond_mean_error", "bm_cond_std_error")


def load(paths):
    rows = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            rows.append(dict(r.pop("cell"), file=Path(p).stem, **r))
    df = pd.DataFrame(rows)
    df["disc"] = df.get("discriminator.id", pd.Series(["RSigW1"] * len(df)))
    df["N"] = df.get("N", pd.Series([np.nan] * len(df)))
    # whatever else the sweep varied identifies the cell alongside the discriminator
    df["process"] = [" ".join(f"{k.split('.')[-1]}={v:g}" for k, v in sorted(r.items())
                              if k in ("bm.drift", "ar.phi") and pd.notna(v)) or "-"
                     for r in df.to_dict("records")]
    df["gen"] = df.get("generator.id", pd.Series(["-"] * len(df)))
    return df


def table(df):
    cell = ["file", "process", "N", "gen", "disc"]
    cols = list(METRICS) + [m for m in EXTRA_METRICS if m in df.columns and df[m].notna().any()]
    agg = df.groupby(cell, dropna=False)[cols].agg(["mean", "std", "count"])
    for m in cols:
        agg[(m, "")] = [f"{mu:.3g} +- {sd:.2g}" if n > 1 else f"{mu:.3g}"
                        for mu, sd, n in zip(agg[(m, "mean")], agg[(m, "std")], agg[(m, "count")])]
    out = agg[[(m, "") for m in cols]].droplevel(1, axis=1)
    out["seeds"] = agg[(cols[0], "count")]
    return out


def paired(df, paired_n=DEFAULT_N):
    """One paired t-test per cell, RS against Sig, then Benjamini-Hochberg.

    `paired_n` keeps the family the size the paper reports. Only the real datasets are
    swept over the reservoir dimension, and the paper compares the two discriminators at
    the default dimension alone: 16 cells x 2 metrics = 32 tests. Letting every N in
    turns SP500 and FOREX into three cells each, which is 48 tests and so a different
    ladder of Benjamini-Hochberg thresholds. Rows with no N are the signature
    discriminator, which has no reservoir, and are always kept. Pass 0 to compare at
    every dimension.
    """
    if paired_n:
        df = df[df.N.isna() | (df.N == paired_n)]
    rows = []
    for metric in ("cov_metric", "acf_metric"):
        for key, g in df.groupby(["file", "process", "N", "gen"], dropna=False):
            rs = g[g.disc.str.startswith("RSig")].set_index("seed")[metric]
            # the signature discriminator is stored without an N; match the cell beside it
            sig = df[(df.file == key[0]) & (df.process == key[1]) & (df.gen == key[3])
                     & ~df.disc.str.startswith("RSig")].set_index("seed")[metric]
            seeds = sorted(set(rs.index) & set(sig.index))
            if len(seeds) < 3:
                continue
            a, b = rs[seeds].values, sig[seeds].values
            rows.append(dict(metric=metric[:3], file=key[0], process=key[1], N=key[2], gen=key[3],
                             n=len(seeds), rs=a.mean(), sig=b.mean(),
                             winner="RS" if a.mean() < b.mean() else "Sig",
                             p=stats.ttest_rel(a, b).pvalue))
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    out["bh"] = (out.index + 1) / len(out) * 0.05
    passing = out.index[out.p <= out.bh]
    out["survives"] = out.index <= (passing.max() if len(passing) else -1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--csv", default=None, help="write the paired tests here")
    ap.add_argument("--paired-n", type=int, default=DEFAULT_N,
                    help="compare the discriminators at this reservoir dimension only "
                         f"(default {DEFAULT_N}, as in the paper); 0 compares at every one")
    args = ap.parse_args()

    df = load(args.jsonl)
    pd.set_option("display.width", 200)
    print(table(df).to_string(), "\n")

    tests = paired(df, args.paired_n)
    if tests.empty:
        return print("no cell has both discriminators on three or more common seeds")
    print(f"{len(tests)} paired tests, Benjamini-Hochberg q<0.05\n")
    print(tests.drop(columns="bh").to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    surv = tests[tests.survives]
    print(f"\n{len(surv)} survive: RS wins {sum(surv.winner == 'RS')}, "
          f"Sig wins {sum(surv.winner == 'Sig')}")
    if args.csv:
        tests.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
