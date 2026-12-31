# -*- coding: utf-8 -*-
"""Learning curves : evolution du R² TEST en fonction de la taille train+val.

Pour SVR, RF, XGBoost (classiques) sur 5 cibles.
Tailles : 20%, 40%, 60%, 80%, 100% de train+val (609 echantillons max).
Agregation sur 3 graines.

Sorties :
  - metriques/learning_curves.xlsx
  - 6_comparaison/learning_curves.png
"""
import sys, io, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "Chargement"))

from Commun import TARGETS, LOG_TARGETS, charger_donnees

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

MODELES = ["SVR", "RF", "XGBoost"]
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
SEEDS_LC = [1, 2, 3]
BP = RACINE / "Hyperparams"


def transformer_log(Y_arr):
    Y = Y_arr.copy().astype(np.float64)
    for j, t in enumerate(TARGETS):
        if t in LOG_TARGETS:
            positif = Y[:, j] > 0
            Y[~positif, j] = np.nan
            Y[positif, j] = np.log10(np.maximum(Y[positif, j], 1e-30))
    return Y.astype(np.float32)


def fit_predict(nom, params, X, y, tr_idx, te_idx):
    mask_tr = ~np.isnan(y[tr_idx]); mask_te = ~np.isnan(y[te_idx])
    tr_ok = tr_idx[mask_tr]; te_ok = te_idx[mask_te]
    if len(tr_ok) < 20 or len(te_ok) < 3:
        return None, None

    def _coerce(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, str):
                try: out[k] = float(v)
                except ValueError: out[k] = v
            else: out[k] = v
        return out

    if nom == "SVR":
        p = _coerce(params)
        sx = StandardScaler().fit(X[tr_ok])
        sy = StandardScaler().fit(y[tr_ok].reshape(-1, 1))
        Xt = sx.transform(X[tr_ok]); Xv = sx.transform(X[te_ok])
        yt_sc = sy.transform(y[tr_ok].reshape(-1, 1)).ravel()
        m = SVR(**p)
        m.fit(Xt, yt_sc)
        pred = sy.inverse_transform(m.predict(Xv).reshape(-1, 1)).ravel()
    elif nom == "RF":
        p = _coerce(params)
        if isinstance(params.get("max_features"), str) and params["max_features"] in ("sqrt", "log2"):
            p["max_features"] = params["max_features"]
        m = RandomForestRegressor(**p, n_jobs=-1, random_state=1)
        m.fit(X[tr_ok], y[tr_ok])
        pred = m.predict(X[te_ok])
    elif nom == "XGBoost":
        p = _coerce(params)
        m = XGBRegressor(**p, n_jobs=-1, random_state=1, verbosity=0)
        m.fit(X[tr_ok], y[tr_ok])
        pred = m.predict(X[te_ok])
    return y[te_ok], pred


def main():
    print("=" * 78)
    print("Learning curves : R² TEST vs taille train+val")
    print(f"Fractions : {FRACTIONS}  ×  Seeds : {SEEDS_LC}")
    print("=" * 78, flush=True)

    # Cle : (modele, cible, fraction) -> liste de R² sur les seeds
    results = {(nom, cible, frac): []
               for nom in MODELES for cible in TARGETS for frac in FRACTIONS}

    for seed in SEEDS_LC:
        print(f"\n--- SEED = {seed} ---", flush=True)
        d = charger_donnees(seed=seed, verbose=False)
        X = d["X"].values.astype(np.float32)
        Y = d["Y"]
        Y_arr = Y[list(TARGETS)].values.astype(np.float32)
        Y_log = transformer_log(Y_arr)
        splits = d["splits"]
        tr_plus_val = np.concatenate([splits["train"], splits["val"]])
        te = splits["test"]
        rng = np.random.RandomState(seed)
        tr_perm = rng.permutation(tr_plus_val)

        for frac in FRACTIONS:
            n = int(frac * len(tr_perm))
            tr = tr_perm[:n]
            t0 = time.time()
            for nom in MODELES:
                bp = json.loads((BP / f"Best_{nom}.json").read_text(encoding="utf-8"))
                for j, cible in enumerate(TARGETS):
                    params = bp["random"][cible]["params"]
                    y = Y_log[:, j]
                    r = fit_predict(nom, params, X, y, tr, te)
                    if r[0] is None: continue
                    y_true_log, y_pred_log = r
                    en_log = cible in LOG_TARGETS
                    y_true = np.power(10.0, y_true_log) if en_log else y_true_log
                    y_pred = np.power(10.0, y_pred_log) if en_log else y_pred_log
                    r2 = r2_score(y_true, y_pred)
                    results[(nom, cible, frac)].append(r2)
            print(f"  frac {frac:.1f} (n={n:3d}) fini en {time.time()-t0:.0f}s", flush=True)

    # Agregation
    print("\n" + "=" * 78)
    print("R² moyen (moyenne ± σ sur 3 seeds)")
    print("=" * 78)

    rows = []
    for nom in MODELES:
        for cible in TARGETS:
            for frac in FRACTIONS:
                vals = results[(nom, cible, frac)]
                if not vals: continue
                m = np.mean(vals); sd = np.std(vals, ddof=1) if len(vals) > 1 else 0
                rows.append({"modele": nom, "cible": cible, "fraction": frac,
                             "n_train": int(frac * 609), "R2_moy": m, "R2_std": sd})

    df = pd.DataFrame(rows)
    out_xls = RACINE / "metriques" / "learning_curves.xlsx"
    df.to_excel(out_xls, index=False)
    print(f"Sauvegarde xlsx : {out_xls}")

    # Figure : 5 cibles × 1 panneau
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), sharey=True)
    colors = {"SVR": "#d94e4e", "RF": "#4a9c4a", "XGBoost": "#4a7cb4"}
    for j, cible in enumerate(TARGETS):
        ax = axes[j]
        for nom in MODELES:
            x_vals = [int(f * 609) for f in FRACTIONS]
            y_vals = [np.mean(results[(nom, cible, f)]) if results[(nom, cible, f)] else np.nan
                      for f in FRACTIONS]
            y_std  = [np.std(results[(nom, cible, f)], ddof=1) if len(results[(nom, cible, f)]) > 1 else 0
                      for f in FRACTIONS]
            ax.errorbar(x_vals, y_vals, yerr=y_std, marker="o", color=colors[nom],
                         label=nom, linewidth=1.8, capsize=3)
        ax.set_xlabel("n_train", fontsize=10)
        ax.set_title(cible, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        if j == 0:
            ax.set_ylabel("R² TEST", fontsize=10)
            ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("Learning curves : évolution du R² TEST avec la taille d'entraînement (3 graines)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_png = BASE / "learning_curves.png"
    plt.savefig(out_png, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Figure : {out_png}")


if __name__ == "__main__":
    main()
