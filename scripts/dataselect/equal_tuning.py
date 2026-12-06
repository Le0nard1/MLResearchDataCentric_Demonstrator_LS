"""
Rebuttal experiment (AISTATS 2027, E5-lite): equal tuning for the competitors.

The tuned weakspot setting was chosen on its own tuning seeds (6100-) over an alpha grid;
in the main comparison the competitors ran at alpha = 0.2 and 1 with the better one read
off the comparison seeds. Here every competitor gets the same treatment as our method:

  stage tune: the alpha grid of the tuning experiment (TUNE_ALPHAS) on the tuning seeds,
              the two tuning region conditions, main headroom; each competitor's alpha is
              chosen by its mean whole-test advantage over the unguided random baseline
              (the criterion of the weakspot tuning) and written to equal_tuning_alpha.json
  stage eval: every competitor at its frozen alpha on comparison seeds (7000-), all 24
              conditions, next to tuned weakspot selection and weakspot-weighted k-center.

Same data, initial model, retraining and salts as budget_v2.run_main, so rows pair with
budget_v2_main.csv.

    python -m scripts.dataselect.equal_tuning --stage tune --seeds 5 --workers 8
    python -m scripts.dataselect.equal_tuning --stage eval --seeds 10 --workers 8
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
from scripts.dataselect.budget import irreducible_loss, top
from scripts.dataselect.pilot_hybrid import kcenter_land

COMPETITORS = ["kcenter", "loss", "jtt", "rho"]
ALPHA_FILE = B.RES / "equal_tuning_alpha.json"


def run(stage, name, region, noise, seed, alphas):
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

    def retrain(idx, w_new=None):
        m = copy.deepcopy(m0)
        mlp = m.named_steps["model"]
        mlp.set_params(max_iter=f["iters_retrain"], early_stopping=False,
                       n_iter_no_change=f["iters_retrain"] + 1)
        mlp.best_loss_ = np.inf
        X_fit, y_fit = np.vstack([X_I, X_R[idx]]), np.concatenate([y_I, y_R[idx]])
        if w_new is None:
            m.fit(X_fit, y_fit)
        else:
            w = np.concatenate([np.ones(len(X_I)), w_new])
            m.fit(X_fit, y_fit, model__sample_weight=w / w.mean())
        return score(m)

    err_R = np.abs(y_R - m0.predict(X_R))
    land = B.surface("knn", U_R, err_R)
    reducible = err_R - irreducible_loss(X_I, y_I, X_R, y_R, seed)
    n, nR = f["n_select"], len(R)
    base = dict(stage=stage, dataset=name, region=region, noise=noise, seed=seed)
    rows = []

    def rs(salt):
        return np.random.RandomState(seed * 100 + salt)

    def reh(g, salt):
        return with_rehearsal(g, n, nR, rs(salt))

    def add(arm, alpha, idx, **kw):
        rows.append({**base, "arm": arm, "alpha": alpha, **retrain(idx, **kw)})

    rand = [retrain(rs(d).choice(nR, n, replace=False)) for d in range(B.N_RANDOM)]
    rows.append({**base, "arm": "random", "alpha": 0.0,
                 **{m: float(np.mean([s[m] for s in rand])) for m in rand[0]}})
    for arm in COMPETITORS:
        for alpha in alphas[arm]:
            k = max(1, int(round(alpha * n)))
            if arm == "kcenter":
                add(arm, alpha, reh(pick_kcenter(U_R, U_I, k), 60))
            elif arm == "loss":
                add(arm, alpha, reh(top(err_R, k), 61))
            elif arm == "jtt":
                g = top(err_R, k)
                idx = reh(g, 62)
                add(arm, alpha, idx, w_new=np.where(np.isin(idx, g), B.JTT_LAMBDA, 1.0))
            elif arm == "rho":
                add(arm, alpha, reh(top(reducible, k), 63))
    if stage == "eval":
        kt = max(1, int(round(t["alpha"] * n)))
        mt = np.flatnonzero(land >= np.quantile(land, t["top_q"]))
        add("ws_tuned", t["alpha"], reh(rs(68).choice(mt, min(kt, len(mt)), replace=False), 69))
        add("wkc", 1.0, kcenter_land(U_R, U_I, land, n))
    return rows


def _safe(args):
    try:
        return run(*args)
    except Exception as e:
        return [dict(zip(["stage", "dataset", "region", "noise", "seed"], args[:5]),
                     arm="ERROR", error=repr(e))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "eval"], required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    if a.stage == "tune":
        alphas = {c: B.TUNE_ALPHAS for c in COMPETITORS}
        jobs = [("tune", d, r, nz, s, alphas) for d in B.DATASETS for r in B.TUNE_REGIONS
                for nz in B.NOISES for s in B.TUNE_SEEDS[: a.seeds]]
    else:
        chosen = json.loads(ALPHA_FILE.read_text())
        alphas = {c: [chosen[c]] for c in COMPETITORS}
        jobs = [("eval", d, r, nz, s, alphas) for d in B.DATASETS for r in B.REGIONS
                for nz in B.NOISES for s in B.MAIN_SEEDS[: a.seeds]]
    t0 = time.time()
    out = Parallel(n_jobs=a.workers, verbose=5)(delayed(_safe)(j) for j in jobs)
    df = pd.DataFrame([r for rows in out for r in rows])
    path = B.RES / f"equal_tuning_{a.stage}.csv"
    df.to_csv(path, index=False)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f}s -> {path}")
    if a.stage == "tune":
        d = df[df.arm != "ERROR"]
        k = ["dataset", "region", "noise", "seed"]
        r = d[d.arm == "random"].set_index(k).mae
        g = d[d.arm.isin(COMPETITORS)].copy()
        g["red"] = 100 * (r.loc[list(map(tuple, g[k].values))].values - g.mae) / \
            r.loc[list(map(tuple, g[k].values))].values
        tab = g.groupby(["arm", "alpha"]).red.mean().unstack()
        print(tab.round(2).to_string())
        chosen = {arm: float(tab.loc[arm].idxmax()) for arm in COMPETITORS}
        ALPHA_FILE.write_text(json.dumps(chosen))
        print("chosen:", chosen)


if __name__ == "__main__":
    main()
