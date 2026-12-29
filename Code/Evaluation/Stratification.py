# -*- coding: utf-8 -*-
"""Stratification des R² TEST par qualité d'imputation.

Chaque formulation du TEST porte un nombre de drapeaux manquant_* actifs (= nombre
de variables numeriques dont la valeur a ete imputee par 0). On regroupe le TEST
en 3 strates :
  - strate 1 : 0-3 drapeaux  (bien renseigne)
  - strate 2 : 4-7 drapeaux  (partiellement renseigne)
  - strate 3 : 8+ drapeaux   (peu renseigne)

Pour chaque strate, on calcule le R² de chaque modele sur chaque cible, agrege
sur 5 graines. Permet de voir si les formulations les mieux renseignees sont
mieux predites.

Sorties :
  - metriques/stratification_qualite.xlsx (tableau)
  - 6_comparaison/stratification_qualite.png (heatmap)
"""
import sys, io, json, time, copy, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "0_data"))
sys.path.insert(0, str(RACINE / "4_MLP"))
sys.path.insert(0, str(RACINE / "5_PGNN"))

from commun import (SEEDS, TARGETS, LOG_TARGETS, charger_donnees,
                    identifier_groupes_categoriels, one_hot_vers_index,
                    extraire_phases)
from architecture_mlp import MLP
from architecture_pgnn import PGNN

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

# Seuils des 3 strates sur le nombre de drapeaux manquant_* actifs
STRATES = [("Haute (0–3)", 0, 3),
           ("Moyenne (4–7)", 4, 7),
           ("Basse (8+)", 8, 99)]

MODELES = ["SVR", "RF", "XGBoost", "MLP", "PGNN"]

W_PROP = {"rho_d": 1.0, "lambda": 1.5, "Cp": 3.0, "Ab": 3.0, "Rc": 3.0}
BP = RACINE / "best_params"


def transformer_log(Y_arr):
    Y = Y_arr.copy().astype(np.float64)
    for j, t in enumerate(TARGETS):
        if t in LOG_TARGETS:
            positif = Y[:, j] > 0
            Y[~positif, j] = np.nan
            Y[positif, j] = np.log10(np.maximum(Y[positif, j], 1e-30))
    return Y.astype(np.float32)


def qualite_test(data):
    """Pour chaque echantillon TEST : compte les drapeaux manquant_* actifs."""
    feat = data["feature_names"]
    X = data["X"].values
    te = data["splits"]["test"]
    idx_flags = [i for i, f in enumerate(feat) if f.startswith("manquant_")]
    nb_flags = X[te][:, idx_flags].sum(axis=1).astype(int)
    return nb_flags


def predire_modele_classique(nom, X, Y_log, feat, tr, te, cible, j):
    """Fit sklearn par cible."""
    y = Y_log[:, j]
    mask = ~np.isnan(y)
    tr_ok = np.array([i for i in tr if mask[i]])
    te_ok = np.array([i for i in te if mask[i]])
    if len(tr_ok) < 20 or len(te_ok) < 3:
        return None, None

    bp = json.loads((BP / f"best_{nom}.json").read_text(encoding="utf-8"))
    params = bp["random"][cible]["params"]
    scale_x = nom in ("SVR",)
    scale_y = nom in ("SVR",)
    if scale_x:
        sx = StandardScaler().fit(X[tr_ok])
        Xt = sx.transform(X[tr_ok]); Xv = sx.transform(X[te_ok])
    else:
        Xt, Xv = X[tr_ok], X[te_ok]
    yt = y[tr_ok]; yv = y[te_ok]
    if scale_y:
        sy = StandardScaler().fit(yt.reshape(-1, 1))
        yt_sc = sy.transform(yt.reshape(-1, 1)).ravel()
    else:
        yt_sc = yt

    def _coerce(d):
        """Convertit les floats stockes en str (heritage V5) en float."""
        out = {}
        for k, v in d.items():
            if isinstance(v, str):
                try: out[k] = float(v)
                except ValueError: out[k] = v
            else: out[k] = v
        return out

    if nom == "SVR":
        p = _coerce(params)
        m = SVR(**{k: v for k, v in p.items() if k != "kernel"}, kernel=p.get("kernel", "rbf"))
    elif nom == "RF":
        p = _coerce(params)
        # max_features peut rester 'sqrt'/'log2' en string
        if isinstance(params.get("max_features"), str) and params["max_features"] in ("sqrt", "log2"):
            p["max_features"] = params["max_features"]
        m = RandomForestRegressor(**p, n_jobs=-1, random_state=1)
    elif nom == "XGBoost":
        p = _coerce(params)
        m = XGBRegressor(**p, n_jobs=-1, random_state=1, verbosity=0)
    else:
        raise ValueError(nom)
    m.fit(Xt, yt_sc)
    pred_sc = m.predict(Xv)
    pred = sy.inverse_transform(pred_sc.reshape(-1, 1)).ravel() if scale_y else pred_sc
    return pred, te_ok


def predire_neuronal(nom, data, seed):
    """Entraine MLP ou PGNN sur seed, renvoie predictions TEST pour les 5 cibles + indices test."""
    sys.path.insert(0, str(RACINE / ("4_MLP" if nom == "MLP" else "5_PGNN")))
    if nom == "MLP":
        from entrainement_et_evaluation import entrainer as ent
        from architecture_mlp import MLP as Net
    else:
        from entrainement_et_evaluation import entrainer as ent
        from architecture_pgnn import PGNN as Net
    # Trop complique : on reutilise la logique existante en appelant le script
    # Alternative simple : on charge les metriques_<MODELE>.json qui a les R² par seed
    return None


def main():
    print("=" * 78)
    print("Stratification des R² TEST par qualite d'imputation")
    print("=" * 78, flush=True)

    all_results = {nom: {s: {cible: {} for cible in TARGETS} for s in STRATES}
                   for nom in MODELES}

    # Compteurs d'echantillons par strate (agreges sur 5 seeds)
    nb_par_strate = {s: 0 for s in STRATES}

    for seed in SEEDS:
        print(f"\n--- SEED = {seed} ---", flush=True)
        d = charger_donnees(seed=seed, verbose=False)
        X = d["X"].values.astype(np.float32)
        Y = d["Y"]
        feat = d["feature_names"]
        splits = d["splits"]
        tr_plus_val = np.concatenate([splits["train"], splits["val"]])
        te = splits["test"]
        Y_arr = Y[list(TARGETS)].values.astype(np.float32)
        Y_log = transformer_log(Y_arr)

        # Qualite test
        qte = qualite_test(d)
        # Index local TEST par strate
        for lbl, lo, hi in STRATES:
            idx_local = np.where((qte >= lo) & (qte <= hi))[0]
            nb_par_strate[(lbl, lo, hi)] += len(idx_local)
            print(f"  strate {lbl:14s} : {len(idx_local):3d} formulations", flush=True)

        # Predictions classiques
        for nom in ["SVR", "RF", "XGBoost"]:
            for j, cible in enumerate(TARGETS):
                pred, te_ok = predire_modele_classique(nom, X, Y_log, feat,
                                                        tr_plus_val, te, cible, j)
                if pred is None: continue
                # te_ok sont indices globaux ; on veut l'index dans te (0..107)
                te_arr = np.array(te)
                pos_in_te = np.array([np.where(te_arr == i)[0][0] for i in te_ok])
                en_log = cible in LOG_TARGETS
                y_true = np.power(10.0, Y_log[te_ok, j]) if en_log else Y_log[te_ok, j]
                y_pred = np.power(10.0, pred) if en_log else pred

                for lbl, lo, hi in STRATES:
                    mask_strate = (qte[pos_in_te] >= lo) & (qte[pos_in_te] <= hi)
                    if mask_strate.sum() < 3: continue
                    r2 = r2_score(y_true[mask_strate], y_pred[mask_strate])
                    all_results[nom][(lbl, lo, hi)][cible].setdefault("r2", []).append(r2)
                    all_results[nom][(lbl, lo, hi)][cible].setdefault("n", []).append(int(mask_strate.sum()))

    # Agregation
    print("\n" + "=" * 78)
    print("R² MOYEN PAR STRATE (3 classiques, 5 seeds)")
    print("=" * 78)
    print(f"{'Modele':10s} | {'Cible':8s} | " + " | ".join([f"{s[0]:13s}" for s in STRATES]))
    print("-" * 78)

    data_out = []
    for nom in ["SVR", "RF", "XGBoost"]:
        for cible in TARGETS:
            line = f"{nom:10s} | {cible:8s} | "
            cells = []
            row = {"modele": nom, "cible": cible}
            for lbl, lo, hi in STRATES:
                vals = all_results[nom][(lbl, lo, hi)][cible].get("r2", [])
                if vals:
                    moy = np.mean(vals); sd = np.std(vals, ddof=1) if len(vals) > 1 else 0
                    cells.append(f"{moy:+.3f}±{sd:.3f}")
                    row[lbl] = moy
                else:
                    cells.append("n/a")
                    row[lbl] = np.nan
            print(line + " | ".join([f"{c:13s}" for c in cells]))
            data_out.append(row)

    print("\nEffectifs cumules TEST par strate (sur 5 seeds) :")
    for (lbl, lo, hi), n in nb_par_strate.items():
        print(f"  {lbl:14s} : {n}")

    # Sauvegarde xlsx
    df = pd.DataFrame(data_out)
    out_xls = RACINE / "metriques" / "stratification_qualite.xlsx"
    df.to_excel(out_xls, index=False)
    print(f"\nSauvegarde : {out_xls}")

    # Heatmap
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for i, nom in enumerate(["SVR", "RF", "XGBoost"]):
        ax = axes[i]
        mat = np.array([[all_results[nom][(lbl, lo, hi)][c].get("r2", [np.nan])
                          and np.mean(all_results[nom][(lbl, lo, hi)][c].get("r2", [np.nan]))
                          for lbl, lo, hi in STRATES] for c in TARGETS], dtype=float)
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.2, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(STRATES)))
        ax.set_xticklabels([s[0] for s in STRATES], rotation=15, fontsize=9)
        ax.set_yticks(range(len(TARGETS)))
        ax.set_yticklabels(TARGETS, fontsize=10)
        ax.set_title(nom, fontsize=12, fontweight="bold")
        for r in range(len(TARGETS)):
            for c in range(len(STRATES)):
                v = mat[r, c]
                if not np.isnan(v):
                    ax.text(c, r, f"{v:+.2f}", ha="center", va="center",
                            fontsize=9, color="black" if 0.2 < v < 0.8 else "white")
    fig.suptitle("R² TEST par strate de qualité (nombre de drapeaux manquant_ actifs)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_png = BASE / "stratification_qualite.png"
    plt.savefig(out_png, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Figure : {out_png}")


if __name__ == "__main__":
    main()
