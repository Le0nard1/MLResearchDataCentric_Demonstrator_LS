"""
Analysis of the equal-tuning experiment (``equal_tuning.py``) for the thesis, Chapter 4.

Every competitor was tuned over the alpha grid of the weakspot tuning on the tuning seeds; here
all arms are evaluated at their frozen alpha on the comparison seeds (24 conditions: 3 tasks x
4 region conditions x clean/outlier labels). Reported per arm: mean error reduction against the
unguided random baseline (mean of several random draws per seed) in percent; a 95% bootstrap
interval that resamples seeds; the number of conditions with a significantly better / worse result
(Wilcoxon over seeds, Holm-corrected over arms x conditions, p < 0.05); and paired differences
between selected arms. A consistency check compares the two weakspot arms with the main comparison
(budget_v2_main.csv), which uses the same seeds and data.

    python -m scripts.dataselect.analyse_equal_tuning
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CSV = "data/experiment_results/data_selective_training/equal_tuning_eval.csv"
MAIN = "data/experiment_results/data_selective_training/budget_v2_main.csv"
KEY = ["dataset", "region", "noise", "seed"]
RNG = np.random.default_rng(0)


def holm(p):
    p = np.asarray(p, dtype=float)
    order, m, adj, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def seed_boot(g, n=2000):
    """95% interval of the mean of g (indexed by KEY), resampling seeds."""
    per_seed = g.groupby(level="seed").mean()
    seeds = per_seed.index.values
    boot = [per_seed.loc[RNG.choice(seeds, len(seeds))].mean() for _ in range(n)]
    return np.percentile(boot, [2.5, 97.5])


def gains(d):
    base = d[d.arm == "random"].set_index(KEY).mae
    out = {}
    for arm in d.arm.unique():
        if arm == "random":
            continue
        x = d[d.arm == arm].set_index(KEY).mae
        out[arm] = (100 * (base - x) / base).dropna()
    return out


def main():
    d = pd.read_csv(CSV)
    d = d[d.arm != "ERROR"]
    alpha = d.groupby("arm").alpha.first()
    G = gains(d)

    # per-condition tests
    rows = []
    for arm, g in G.items():
        for cond, s in g.groupby(level=["dataset", "region", "noise"]):
            p = wilcoxon(s).pvalue if (s != 0).any() else 1.0
            rows.append(dict(arm=arm, cond=cond, mean=s.mean(), p=p))
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p.values)
    wl = r.assign(s=np.where(r.p_holm < 0.05, np.sign(r["mean"]), 0)).groupby("arm").s.agg(
        lambda v: f"{(v > 0).sum()}/{(v < 0).sum()}")

    print(f"{'arm':10s} {'alpha':>5s} {'mean':>6s}  95% CI (seeds)   W/L   per task (clean/outlier)")
    for arm in sorted(G, key=lambda a: -G[a].mean()):
        g = G[arm]
        lo, hi = seed_boot(g)
        per = g.groupby(level=["dataset", "noise"]).mean().round(1).unstack()
        per_s = "  ".join(f"{t}:{per.loc[t,'clean']}/{per.loc[t,'outlier']}" for t in per.index)
        print(f"{arm:10s} {alpha[arm]:5.2f} {g.mean():6.2f}  [{lo:5.2f},{hi:5.2f}]  {wl[arm]:>5s}   {per_s}")

    print("\npaired differences (percentage points of the random baseline):")
    base = d[d.arm == "random"].set_index(KEY).mae
    for a1, a2 in [("wkc", "kcenter"), ("ws_tuned", "rho"), ("ws_tuned", "kcenter"),
                   ("ws_tuned", "loss"), ("ws_tuned", "jtt"), ("rho", "kcenter")]:
        x1 = d[d.arm == a1].set_index(KEY).mae
        x2 = d[d.arm == a2].set_index(KEY).mae
        diff = (100 * (x2 - x1) / base).dropna()
        lo, hi = seed_boot(diff)
        print(f"  {a1:9s} vs {a2:8s}: {diff.mean():6.2f} [{lo:5.2f},{hi:5.2f}]  p={wilcoxon(diff).pvalue:.1e}")

    # table values as in the paper: reduction of the condition means, averaged over the region
    # conditions (reproduces Table 1 of Paper A for the arms shared with the main comparison)
    C = ["dataset", "region", "noise"]
    mm = d.groupby(C + ["arm"]).mae.mean().unstack()
    print("\nreduction of condition means (paper definition):")
    for arm in [a for a in mm.columns if a != "random"]:
        red = 100 * (mm["random"] - mm[arm]) / mm["random"]
        per = red.groupby(level=["dataset", "noise"]).mean().round(1)
        print(f"  {arm:9s} all={red.mean():6.2f}  " + "  ".join(f"{k[0]}/{k[1]}:{v}" for k, v in per.items()))

    # consistency with the main comparison (same seeds and data)
    try:
        m = pd.read_csv(MAIN)
        for arm in ["random", "ws_tuned"]:
            a = m[m.arm == arm].groupby(KEY).mae.mean()
            b = d[d.arm == arm].set_index(KEY).mae
            j = a.to_frame("m").join(b.to_frame("e"), how="inner")
            print(f"consistency {arm}: {len(j)} paired runs, max |difference| = {(j.m - j.e).abs().max():.2e}")
    except FileNotFoundError:
        print("\nmain comparison file not found")


if __name__ == "__main__":
    main()
