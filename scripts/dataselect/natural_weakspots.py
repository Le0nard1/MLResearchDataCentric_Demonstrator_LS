"""
Rebuttal experiment (AISTATS 2027, reviewer mt4v Q1 / W3): the training-budget comparison
of Section 4.4 WITHOUT a constructed weak region.

Data, split, initial model, reserve, budget, retraining and every arm are exactly those of
``budget_v2.run_main`` and ``pilot_hybrid.run``; the only change is the region condition
``none`` (no thinning, no ripple), so the weakspot is whatever the model gets wrong. Besides
the six real datasets of Table 1, four higher-dimensional datasets of the same Grinsztajn
suite are added (cpu_act d=21, pol d=26, elevators d=16, house_16H d=16). Fresh seeds.

Arms: all_data, random (5 draws), uniform, kcenter_a1, rho (alpha=0.2), ws_tuned,
kc_land (weakspot-weighted k-center), kc_land_perm (permuted-error control), ens_var
(top predictive variance of a 5-member bootstrap ensemble of the initial model, alpha=1).

Besides the whole test MAE, each row records the test error inside / outside the DETECTED
weakspot: test points whose kNN-smoothed reserve error (no test labels used) lies in the
top 30% of the reserve surface, the region of the tuned setting.

    python -m scripts.dataselect.natural_weakspots --smoke
    python -m scripts.dataselect.natural_weakspots --seeds 20 --workers 19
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
from scipy.spatial import cKDTree

from scripts.weakspot.models import build_model
from scripts.dataselect.baselines import pick_kcenter, with_rehearsal
from scripts.dataselect import budget as BU
from scripts.dataselect import budget_v2 as B
from scripts.dataselect.pilot_hybrid import kcenter_land

# Higher-dimensional members of the same suite (OpenML study 336): id and target.
EXTRA = {"cpu_act": (44132, "usr"), "pol": (44133, "foo"),
         "elevators": (44134, "Goal"), "house_16H": (44139, "price")}
BU.OPENML.update(EXTRA)
REAL = ["houses", "medical_charges", "diamonds", "sulfur", "brazilian_houses", "nyc_taxi"]
HIGHDIM = ["elevators", "house_16H", "cpu_act", "pol"]
DATASETS = REAL + HIGHDIM
NOISES = ["clean", "outlier"]
SEEDS = list(range(8000, 8050))                  # fresh: never used in the paper
OUT = B.RES / "natural_weakspots.csv"
N_ENS = 5


def run(name, noise, seed):
    BU.OPENML.update(EXTRA)                      # workers unpickle run without module init
    f = B.FIXED
    t = json.loads(B.TUNED_FILE.read_text())
    X, y, I, R, X_ev, y_ev, _, to_U, rng = B.make(name, "none", noise, seed)
    X_I, y_I, X_R, y_R = X[I], y[I], X[R], y[R]
    U_I, U_R, U_ev = to_U(X_I), to_U(X_R), to_U(X_ev)
    m0 = build_model("mlp", complexity=f["complexity"], iterations=f["iters_initial"],
                     warm_start=True, early_stopping=True)
    m0.fit(X_I, y_I)

    err_R = np.abs(y_R - m0.predict(X_R))
    land = B.surface("knn", U_R, err_R)          # min-max scaled, as in the paper
    thr = np.quantile(land, t["top_q"])
    # Detected weakspot on the test set, from reserve errors only (no test labels).
    raw = BU.landscape(U_R, err_R, f["k_diag"])
    dist, idx = cKDTree(U_R).query(U_ev, k=f["k_diag"])
    w = 1.0 / np.maximum(dist, 1e-12)
    surf_ev = (w * raw[idx]).sum(1) / w.sum(1)
    in_ev = surf_ev >= np.quantile(raw, t["top_q"])

    def score(m):
        e = np.abs(y_ev - m.predict(X_ev))
        return dict(mae=float(e.mean()), err_in=float(e[in_ev].mean()),
                    err_out=float(e[~in_ev].mean()))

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

    s0 = score(m0)
    base = dict(dataset=name, noise=noise, seed=seed, d=X.shape[1],
                init_mae=s0["mae"], init_in=s0["err_in"], init_out=s0["err_out"],
                share_in=float(in_ev.mean()))
    rows = []
    n, nR = f["n_select"], len(R)

    def rs(salt):
        return np.random.RandomState(seed * 100 + salt)

    def add(arm, idx=None, **kw):
        rows.append({**base, "arm": arm, **retrain(idx, **kw)})

    def reh(g, salt):
        return with_rehearsal(g, n, nR, rs(salt))

    add("all_data", X_fit=X, y_fit=y)
    rand = [retrain(rs(d).choice(nR, n, replace=False)) for d in range(B.N_RANDOM)]
    rows.append({**base, "arm": "random",
                 **{k: float(np.mean([s[k] for s in rand])) for k in rand[0]}})
    add("uniform", BU.pick_stratified(U_R, n, rs(50)))
    add("kcenter_a1", reh(pick_kcenter(U_R, U_I, n), 60))
    k = int(round(f["alpha"] * n))
    reducible = err_R - BU.irreducible_loss(X_I, y_I, X_R, y_R, seed)
    add("rho", reh(BU.top(reducible, k), 63))
    kt = max(1, int(round(t["alpha"] * n)))
    mt = np.flatnonzero(land >= thr)
    add("ws_tuned", reh(rs(68).choice(mt, min(kt, len(mt)), replace=False), 69))
    add("kc_land", kcenter_land(U_R, U_I, land, n))
    land_perm = B.surface("knn", U_R, rs(134).permutation(err_R))
    add("kc_land_perm", kcenter_land(U_R, U_I, land_perm, n))
    preds = []
    for b in range(N_ENS):                       # bootstrap ensemble of the initial model
        bi = rs(200 + b).choice(len(X_I), len(X_I), replace=True)
        mb = build_model("mlp", complexity=f["complexity"], iterations=f["iters_initial"],
                         random_state=1000 + b, warm_start=True, early_stopping=True)
        mb.fit(X_I[bi], y_I[bi])
        preds.append(mb.predict(X_R))
    add("ens_var", BU.top(np.var(preds, axis=0), n))
    return rows


def _safe(args):
    try:
        return run(*args)
    except Exception as e:
        return [dict(zip(["dataset", "noise", "seed"], args), arm="ERROR", error=repr(e))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=19)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    for name in DATASETS:                        # download/cache once, before the workers
        BU._openml(name)
    B.FIXED.update(main=True)
    if a.smoke:
        jobs = [(d, "clean", SEEDS[0]) for d in ["houses", "house_16H"]]
        out_file = B.RES / "natural_weakspots_smoke.csv"
    else:
        jobs = list(itertools.product(DATASETS, NOISES, SEEDS[: a.seeds]))
        out_file = OUT
    from joblib import Parallel, delayed
    t0 = time.time()
    out = Parallel(n_jobs=a.workers, verbose=5)(delayed(_safe)(j) for j in jobs)
    pd.DataFrame([r for rows in out for r in rows]).to_csv(out_file, index=False)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f}s -> {out_file}")


if __name__ == "__main__":
    main()
