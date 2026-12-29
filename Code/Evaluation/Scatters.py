# -*- coding: utf-8 -*-
"""Scatters prediction vs mesure, par modele.

Pour chaque modele, genere 1 figure avec 5 sous-graphes (layout 2-2-1) :
- un scatter par cible
- annotations R2, MAE, RMSE, n

Les predictions sont re-generees par un fit TRAIN+VAL puis predict sur TEST
pour un seul seed (seed principal = 1). Le but : illustration visuelle.
Les metriques agregees 5 seeds sont dans metriques/metriques_<NOM>.json.
"""
import sys, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "0_data"))
sys.path.insert(0, str(RACINE / "4_MLP"))
sys.path.insert(0, str(RACINE / "5_PGNN"))
from commun import SEEDS, TARGETS, LOG_TARGETS, charger_donnees, SEED_PRINCIPAL

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

FIG = RACINE / "figures"; FIG.mkdir(exist_ok=True)
BP_DIR = RACINE / "best_params"

UNITES = {"rho_d": "kg/m³", "lambda": "W/(m·K)", "Cp": "J/(kg·K)", "Ab": "%", "Rc": "MPa"}
NOMS_LONGS = {"rho_d": "Masse volumique sèche",
              "lambda": "Conductivité thermique",
              "Cp": "Capacité thermique massique",
              "Ab": "Absorption d'eau",
              "Rc": "Résistance à la compression"}


def prep_cible_classique(y_raw, tr_idx, cible):
    mask = ~np.isnan(y_raw)
    en_log = cible in LOG_TARGETS
    y = y_raw.copy()
    if en_log:
        positif = (y_raw > 0) & mask
        y = np.where(positif, np.log10(np.maximum(y_raw, 1e-30)), np.nan)
        mask = positif
    tr = np.array([i for i in tr_idx if mask[i]])
    if len(tr) < 20: return None
    z = np.abs((y[tr] - y[tr].mean()) / (y[tr].std() + 1e-12))
    tr = tr[z <= 6.0]
    return tr, y, en_log


def predire_classique(nom, X, Y, feature_names, tr_idx, te_idx, seed):
    bp = json.loads((BP_DIR / f"best_{nom}.json").read_text(encoding="utf-8"))["random"]
    preds = {}
    for cible in TARGETS:
        if cible not in bp: preds[cible] = None; continue
        params = bp[cible]["params"]
        y_raw = Y[cible].values.astype(np.float64)
        prep = prep_cible_classique(y_raw, tr_idx, cible)
        if prep is None: preds[cible] = None; continue
        tr, y, en_log = prep
        te_valide = np.array([i for i in te_idx if not np.isnan(y[i])])
        if len(te_valide) < 3: preds[cible] = None; continue

        if nom == "SVR":
            p = dict(params)
            sx = StandardScaler().fit(X[tr])
            sy = StandardScaler().fit(y[tr].reshape(-1, 1))
            Xt = sx.transform(X[tr]); Xe = sx.transform(X[te_valide])
            yt_std = sy.transform(y[tr].reshape(-1, 1)).ravel()
            m = SVR(**p); m.fit(Xt, yt_std)
            yp = sy.inverse_transform(m.predict(Xe).reshape(-1, 1)).ravel()
        elif nom == "RF":
            p = dict(params)
            if isinstance(p.get("max_features"), str) and p["max_features"] not in ("sqrt", "log2"):
                try: p["max_features"] = float(p["max_features"])
                except ValueError: pass
            m = RandomForestRegressor(**p, random_state=seed, n_jobs=-1)
            m.fit(X[tr], y[tr]); yp = m.predict(X[te_valide])
        elif nom == "XGBoost":
            m = XGBRegressor(**params, random_state=seed, n_jobs=-1, verbosity=0)
            m.fit(X[tr], y[tr]); yp = m.predict(X[te_valide])
        if en_log:
            y_true = np.power(10.0, y[te_valide])
            y_pred = np.power(10.0, yp)
        else:
            y_true = y[te_valide]; y_pred = yp
        preds[cible] = (y_true, y_pred, int(len(y_true)))
    return preds


def predire_neuronaux(nom, X, Y, feature_names, tr_idx, te_idx, seed):
    """Utilise les scripts d'entrainement du modele neuronal."""
    import importlib.util
    # On ajoute le bon dossier au path pour que l'import relatif "from architecture_xxx import ..." marche
    dossier = RACINE / ("4_MLP" if nom == "MLP" else "5_PGNN")
    if str(dossier) not in sys.path:
        sys.path.insert(0, str(dossier))
    train_file = dossier / "entrainement_et_evaluation.py"
    spec = importlib.util.spec_from_file_location(f"train_{nom.lower()}", train_file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

    Y_arr = Y[list(TARGETS)].values.astype(np.float32)
    Y_log = mod.transformer_log(Y_arr)
    pred_norm, y_min, y_rng = mod.entrainer(X, Y_log, feature_names, tr_idx, te_idx, seed)
    pred_log = pred_norm * y_rng + y_min
    y_te_log = Y_log[te_idx]

    preds = {}
    for j, cible in enumerate(TARGETS):
        m = ~np.isnan(y_te_log[:, j])
        if m.sum() < 3: preds[cible] = None; continue
        en_log = cible in LOG_TARGETS
        if en_log:
            y_true = np.power(10.0, y_te_log[m, j])
            y_pred = np.power(10.0, pred_log[m, j])
        else:
            y_true = y_te_log[m, j]; y_pred = pred_log[m, j]
        preds[cible] = (y_true, y_pred, int(m.sum()))
    return preds


def figure_scatters(nom, preds, chemin):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()
    axes[5].axis("off")  # layout 2-2-1 (5 scatters, le 6e vide)
    for i, cible in enumerate(TARGETS):
        ax = axes[i]
        p = preds.get(cible)
        if p is None:
            ax.text(0.5, 0.5, "pas assez de donnees", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(NOMS_LONGS[cible]); continue
        y_true, y_pred, n = p
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        vmin, vmax = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        marge = 0.05 * (vmax - vmin)
        ax.plot([vmin-marge, vmax+marge], [vmin-marge, vmax+marge], "k--", lw=1, alpha=0.6)
        ax.scatter(y_true, y_pred, alpha=0.65, s=35, edgecolor="k", linewidth=0.3)
        ax.set_xlabel(f"Valeur mesurée [{UNITES[cible]}]")
        ax.set_ylabel(f"Valeur prédite [{UNITES[cible]}]")
        ax.set_title(f"{NOMS_LONGS[cible]} ({cible})")
        ax.grid(True, alpha=0.3)
        txt = f"R² = {r2:+.3f}\nMAE = {mae:.3g}\nRMSE = {rmse:.3g}\nn = {n}"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.85),
                fontsize=9)
    fig.suptitle(f"{nom} — prédictions vs mesures sur TEST (seed = {SEED_PRINCIPAL})",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {chemin.name}", flush=True)


def main():
    print(f"Figures scatters par modele (seed = {SEED_PRINCIPAL}) :", flush=True)
    d = charger_donnees(seed=SEED_PRINCIPAL, verbose=False)
    X = d["X"].values.astype(np.float32); Y = d["Y"]
    feature_names = d["feature_names"]
    tr_plus_val = np.concatenate([d["splits"]["train"], d["splits"]["val"]])
    te = d["splits"]["test"]

    for nom in ["SVR", "RF", "XGBoost"]:
        preds = predire_classique(nom, X, Y, feature_names, tr_plus_val, te, SEED_PRINCIPAL)
        figure_scatters(nom, preds, FIG / f"scatter_{nom}.png")

    for nom in ["MLP", "PGNN"]:
        preds = predire_neuronaux(nom, X, Y, feature_names, tr_plus_val, te, SEED_PRINCIPAL)
        figure_scatters(nom, preds, FIG / f"scatter_{nom}.png")

    print(f"\nTotal figures : 5 scatters sauvegardes dans {FIG}")


if __name__ == "__main__":
    main()
