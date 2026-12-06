"""
Analysis of the natural-weakspot experiment (``natural_weakspots.py``) for the thesis, Chapter 5.

Error reduction of each arm against the unguided random baseline (mean of five draws), in percent,
per run (dataset x noise x seed), averaged per dataset and over all runs; Wilcoxon signed-rank test
against zero, Holm-corrected over arms x datasets; paired differences between selected arms with a
bootstrap interval over the paired runs.

    python -m scripts.dataselect.analyse_natural_weakspots
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CSV = "data/experiment_results/data_selective_training/natural_weakspots.csv"
KEY = ["dataset", "noise", "seed"]
ARMS = ["all_data", "uniform", "kcenter_a1", "rho", "ws_tuned", "kc_land", "kc_land_perm", "ens_var"]


def holm(p):
    p = np.asarray(p, dtype=float)
    order, m, adj, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    d = pd.read_csv(CSV)
    base = d[d.arm == "random"].set_index(KEY)
    rows = []
    for arm in ARMS:
        j = d[d.arm == arm].set_index(KEY).join(base, rsuffix="_b", how="inner")
        j["g"] = 100 * (j.mae_b - j.mae) / j.mae_b
        j["gi"] = 100 * (j.err_in_b - j.err_in) / j.err_in_b
        for ds, s in j.groupby(level=0):
            rows.append(dict(arm=arm, ds=ds, g=s.g.mean(), gi=s.gi.mean(), p=wilcoxon(s.g).pvalue))
        rows.append(dict(arm=arm, ds="ALL", g=j.g.mean(), gi=j.gi.mean(), p=wilcoxon(j.g).pvalue))
    r = pd.DataFrame(rows)
    per = r.ds != "ALL"
    r.loc[per, "p_holm"] = holm(r.loc[per, "p"].values)
    print(r.pivot(index="arm", columns="ds", values="g").round(1).to_string())
    print(r[r.ds == "ALL"][["arm", "g", "gi"]].round(1).to_string(index=False))
    sig = r[per].assign(s=lambda z: np.where(z.p_holm < 0.01, np.sign(z.g), 0))
    print(sig.groupby("arm").s.agg(lambda v: f"{(v > 0).sum()}/{(v < 0).sum()}").to_string())

    for a1, a2 in [("kc_land", "kcenter_a1"), ("kc_land", "kc_land_perm"),
                   ("ws_tuned", "rho"), ("kc_land", "ens_var")]:
        x1, x2 = d[d.arm == a1].set_index(KEY), d[d.arm == a2].set_index(KEY)
        j = x1.join(x2, rsuffix="_2").join(base[["mae"]].rename(columns={"mae": "mb"}))
        diff = 100 * (j.mae_2 - j.mae) / j.mb
        boot = [diff.sample(frac=1, replace=True, random_state=i).mean() for i in range(2000)]
        per_ds = diff.groupby(level=0).mean()
        print(f"{a1} vs {a2}: {diff.mean():.2f} pts "
              f"[{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}], "
              f"p={wilcoxon(diff).pvalue:.1e}, better on {(per_ds > 0).sum()}/{len(per_ds)} datasets")


if __name__ == "__main__":
    main()
