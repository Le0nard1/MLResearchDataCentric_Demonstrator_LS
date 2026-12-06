"""
Rebuttal experiment (AISTATS 2027, reviewer mt4v Q2): how the gain of selection changes as
the budget grows towards the full reserve.

Protocol, datasets, region conditions and arms exactly as in Section 4.4 (``budget_v2.make``,
``pilot_hybrid.kcenter_land``, the tuned setting); only the budget n varies, from 50 to the
full reserve (1500). Fresh seeds 8100-.

    python -m scripts.dataselect.budget_curve --seeds 20 --workers 19
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import time
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scripts.weakspot.models import build_model
from scripts.dataselect.baselines import pick_kcenter, with_rehearsal
from scripts.dataselect import budget_v2 as B
from scripts.dataselect.pilot_hybrid import kcenter_land

BUDGETS = [50, 100, 200, 400, 800, 1500]
SEEDS = list(range(8100, 8150))
OUT = B.RES / "budget_curve.csv"


def run(name, region, noise, seed):
    f = B.FIXED
    t = json.loads(B.TUNED_FILE.read_text())
    X, y, I, R, X_ev, y_ev, region_fn, to_U, rng = B.make(name, region, noise, seed)
    X_I, y_I, X_R, y_R = X[I], y[I], X[R], y[R]
    U_I, U_R = to_U(X_I), to_U(X_R)
    in_ev = region_fn(X_ev)
    m0 = build_model("mlp", complexity=f["complexity"], iterations=f["iters_initial"],
                     warm_start=True, early_stopping=True)
    m0.fit(X_I, y_I)

    def score(m):
        e = np.abs(y_ev - m.predict(X_ev))
        return dict(mae=float(e.mean()), err_in=float(e[in_ev].mean()))

    def retrain(idx=None, X_fit=None, y_fit=None):
        m = copy.deepcopy(m0)
        mlp = m.named_steps["model"]
        mlp.set_params(max_iter=f["iters_retrain"], early_stopping=False,
                       n_iter_no_change=f["iters_retrain"] + 1)
        mlp.best_loss_ = np.inf
        if X_fit is None:
            X_fit, y_fit = np.vstack([X_I, X_R[idx]]), np.concatenate([y_I, y_R[idx]])
        m.fit(X_fit, y_fit)
        return score(m)

    err_R = np.abs(y_R - m0.predict(X_R))
    land = B.surface("knn", U_R, err_R)
    mt = np.flatnonzero(land >= np.quantile(land, t["top_q"]))
    nR = len(R)
    base = dict(dataset=name, region=region, noise=noise, seed=seed)
    rows = [{**base, "n": nR, "arm": "all_data", **retrain(X_fit=X, y_fit=y)}]

    def rs(salt):
        return np.random.RandomState(seed * 100 + salt)

    for n in BUDGETS:
        n = min(n, nR)
        add = lambda arm, idx: rows.append({**base, "n": n, "arm": arm, **retrain(idx)})
        rand = [retrain(rs(d).choice(nR, n, replace=False)) for d in range(B.N_RANDOM)]
        rows.append({**base, "n": n, "arm": "random",
                     **{k: float(np.mean([s[k] for s in rand])) for k in rand[0]}})
        add("kcenter_a1", pick_kcenter(U_R, U_I, n))
        kt = max(1, int(round(t["alpha"] * n)))
        g = rs(68).choice(mt, min(kt, len(mt)), replace=False)
        add("ws_tuned", with_rehearsal(g, n, nR, rs(69)))
        add("kc_land", kcenter_land(U_R, U_I, land, n))
    return rows


def _safe(args):
    try:
        return run(*args)
    except Exception as e:
        return [dict(zip(["dataset", "region", "noise", "seed"], args), arm="ERROR",
                     error=repr(e))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=19)
    a = ap.parse_args()
    jobs = list(itertools.product(B.DATASETS, B.REGIONS, B.NOISES, SEEDS[: a.seeds]))
    from joblib import Parallel, delayed
    t0 = time.time()
    out = Parallel(n_jobs=a.workers, verbose=5)(delayed(_safe)(j) for j in jobs)
    pd.DataFrame([r for rows in out for r in rows]).to_csv(OUT, index=False)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
