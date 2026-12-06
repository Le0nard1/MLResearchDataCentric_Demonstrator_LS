"""
Wall-clock cost of each selection step in the training-budget pipeline (Section 4.4),
against one retraining. Median over three seeds (7000-7002) of the three main tasks, hard
region, clean labels. Writes timing_pipeline.csv next to the other results.

    python -m scripts.dataselect.timing_pipeline
"""
import time, copy, json, os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scripts.weakspot.models import build_model
from scripts.dataselect.baselines import pick_kcenter
from scripts.dataselect import budget as BU, budget_v2 as B
from scripts.dataselect.pilot_hybrid import kcenter_land
from scripts.dataselect import pilot_craig_glister as CG

f = B.FIXED; t = json.loads(B.TUNED_FILE.read_text())
rows = []
for name in ["houses", "medical_charges", "synth2d"]:
    for seed in (7000, 7001, 7002):
        X, y, I, R, X_ev, y_ev, _, to_U, rng = B.make(name, "hard", "clean", seed)
        X_I, y_I, X_R, y_R = X[I], y[I], X[R], y[R]
        U_I, U_R = to_U(X_I), to_U(X_R)
        n, nR = f["n_select"], len(R)
        T = {}
        def tm(key, fn):
            s = time.perf_counter(); out = fn(); T[key] = time.perf_counter() - s; return out
        m0 = tm("initial training", lambda: build_model("mlp", complexity=f["complexity"],
                iterations=f["iters_initial"], warm_start=True, early_stopping=True).fit(X_I, y_I))
        def retrain():
            m = copy.deepcopy(m0); mlp = m.named_steps["model"]
            mlp.set_params(max_iter=f["iters_retrain"], early_stopping=False,
                           n_iter_no_change=f["iters_retrain"] + 1); mlp.best_loss_ = np.inf
            idx = np.random.RandomState(0).choice(nR, n, replace=False)
            m.fit(np.vstack([X_I, X_R[idx]]), np.concatenate([y_I, y_R[idx]]))
        tm("retraining (200 epochs)", retrain)
        err_R = tm("errors on reserve", lambda: np.abs(y_R - m0.predict(X_R)))
        tm("random", lambda: np.random.RandomState(1).choice(nR, n, replace=False))
        tm("uniform (k-means)", lambda: BU.pick_stratified(U_R, n, np.random.RandomState(2)))
        tm("k-center", lambda: pick_kcenter(U_R, U_I, n))
        def ws():
            land = B.surface("knn", U_R, err_R)
            mem = np.flatnonzero(land >= np.quantile(land, t["top_q"]))
            return np.random.RandomState(3).choice(mem, min(n, len(mem)), replace=False)
        tm("weakspot selection", ws)
        tm("weakspot-weighted k-center", lambda: kcenter_land(U_R, U_I, B.surface("knn", U_R, err_R), n))
        tm("loss / JTT", lambda: BU.top(err_R, n))
        tm("RHO-LOSS", lambda: BU.top(err_R - BU.irreducible_loss(X_I, y_I, X_R, y_R, seed), n))
        def craig():
            H, w, b = CG.last_layer(m0, X_R); return CG.craig(CG.grads(H, w, b, y_R), n)
        tm("CRAIG", craig)
        def glister():
            H, w, b = CG.last_layer(m0, X_R); h = np.random.RandomState(4).permutation(nR)
            a, v = h[: nR // 2], h[nR // 2:]
            return CG.glister(H[a], y_R[a], H[v], y_R[v], w, b, n // 2)
        tm("GLISTER", glister)
        def ens():
            P = []
            for k in range(5):
                bi = np.random.RandomState(200 + k).choice(len(X_I), len(X_I), replace=True)
                mb = build_model("mlp", complexity=f["complexity"], iterations=f["iters_initial"],
                                 random_state=1000 + k, warm_start=True, early_stopping=True)
                P.append(mb.fit(X_I[bi], y_I[bi]).predict(X_R))
            return BU.top(np.var(P, 0), n)
        tm("ensemble variance", ens)
        rows.append({"dataset": name, "seed": seed, **T})
d = pd.DataFrame(rows)
med = d.drop(columns=["dataset", "seed"]).median()
ret = med["retraining (200 epochs)"]
out = pd.DataFrame({"seconds": med, "x retraining": med / ret,
                    "% of retraining": 100 * med / ret})
pd.set_option("display.width", 200)
print(out.round(3).to_string())
out.to_csv(B.RES / "timing_pipeline.csv")

