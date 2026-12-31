# -*- coding: utf-8 -*-
"""Optuna v6 : re-optimisation des hyperparamètres SVR, RF, XGBoost sur
le vecteur à 71 features (loader V6 avec XRD).

Ne touche pas aux architectures MLP/PGNN (fixées manuellement pour l'article).

Procédure :
- Pour chaque modèle × cible, 60 trials Optuna avec TPE + Median Pruner
- CV 3-fold sur TRAIN+VAL (seed 1, principal)
- Métrique maximisée : R² moyen CV
- Sauvegarde : écrase Hyperparams/Best_<MODELE>.json avec les nouveaux hyperparams

Durée estimée : 3-5h selon la cible la plus coûteuse (SVR Rc avec C élevé).
"""
import sys, io, os, json, time
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "Chargement"))
from Commun import TARGETS, LOG_TARGETS, charger_donnees

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

SEED = 1
MIN_TRAIN = 20
ZMAX = 6.0
CV_SPLITS = 3

N_TRIALS = {
    "SVR":     int(os.environ.get("OPT_N_SVR_V6",  60)),
    "RF":      int(os.environ.get("OPT_N_RF_V6",   60)),
    "XGBoost": int(os.environ.get("OPT_N_XGB_V6",  60)),
}


# ================== Préparation cible ==================
def prep_cible(y_raw, tr_idx, cible):
    mask = ~np.isnan(y_raw)
    en_log = cible in LOG_TARGETS
    y = y_raw.copy()
    if en_log:
        pos = (y_raw > 0) & mask
        y = np.where(pos, np.log10(np.maximum(y_raw, 1e-30)), np.nan)
        mask = pos
    tr = np.array([i for i in tr_idx if mask[i]])
    if len(tr) < MIN_TRAIN:
        return None
    z = np.abs((y[tr] - y[tr].mean()) / (y[tr].std() + 1e-12))
    tr = tr[z <= ZMAX]
    return tr, y, en_log


# ================== CV 3-fold ==================
def cv_r2_sklearn(mname, params, X, y, tr_idx, scale, trial=None):
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    kf = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    scores = []
    for step, (tr, va) in enumerate(kf.split(X_tr)):
        if scale:
            sx = StandardScaler().fit(X_tr[tr])
            Xt = sx.transform(X_tr[tr]); Xv = sx.transform(X_tr[va])
            sy = StandardScaler().fit(y_tr[tr].reshape(-1, 1))
            Yt = sy.transform(y_tr[tr].reshape(-1, 1)).ravel()
            m = _build_model(mname, params); m.fit(Xt, Yt)
            yp = sy.inverse_transform(m.predict(Xv).reshape(-1, 1)).ravel()
        else:
            m = _build_model(mname, params); m.fit(X_tr[tr], y_tr[tr])
            yp = m.predict(X_tr[va])
        scores.append(r2_score(y_tr[va], yp))
        if trial is not None:
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores))


def _build_model(mname, params):
    p = dict(params)
    if mname == "SVR":     return SVR(**p)
    if mname == "RF":      return RandomForestRegressor(**p, random_state=SEED, n_jobs=-1)
    if mname == "XGBoost": return XGBRegressor(**p, random_state=SEED, n_jobs=-1, verbosity=0)


# ================== Espaces de recherche ==================
def space_svr(trial):
    kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])
    p = {"kernel": kernel,
         "C": trial.suggest_float("C", 1e-3, 1e3, log=True),
         "epsilon": trial.suggest_float("epsilon", 1e-4, 1.0, log=True)}
    if kernel == "rbf":
        p["gamma"] = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
    return p


def space_rf(trial):
    return {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth":         trial.suggest_int("max_depth", 3, 25),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 15),
        "max_features":      trial.suggest_float("max_features", 0.3, 1.0),
    }


def space_xgb(trial):
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth":        trial.suggest_int("max_depth", 3, 8),
        "learning_rate":    trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
    }


SPACES = {"SVR": space_svr, "RF": space_rf, "XGBoost": space_xgb}
SCALE_NEEDED = {"SVR": True, "RF": False, "XGBoost": False}


# ================== Optuna par cible pour un modèle ==================
def optuna_one_cible(mname, cible, X, Y, tr_idx):
    y_raw = Y[cible].values.astype(np.float64)
    prep = prep_cible(y_raw, tr_idx, cible)
    if prep is None:
        print(f"    [skip] {cible} : < {MIN_TRAIN} échantillons")
        return None
    tr, y, en_log = prep
    scale = SCALE_NEEDED[mname]
    space = SPACES[mname]

    def objective(trial):
        p = space(trial)
        try:
            return cv_r2_sklearn(mname, p, X, y, tr, scale, trial=trial)
        except optuna.TrialPruned:
            raise
        except Exception as e:
            return -1.0

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS[mname], show_progress_bar=False)
    elapsed = time.time() - t0

    print(f"    {cible:7s}  cv_R²_moy={study.best_value:+.4f}  "
          f"n_train={len(tr)}  elapsed={elapsed:.1f}s  "
          f"best_params=keys({len(study.best_params)})")

    return {
        "params":       study.best_params,
        "cv_r2_moy":    float(study.best_value),
        "n_train":      int(len(tr)),
        "elapsed_s":    float(elapsed),
        "n_trials":     N_TRIALS[mname],
        "log_target":   en_log,
    }


# ================== MAIN ==================
def main():
    print("=" * 78)
    print(f"Optuna V6 — 3 modèles classiques × 5 cibles (71 features)")
    print(f"Trials : SVR={N_TRIALS['SVR']}  RF={N_TRIALS['RF']}  XGBoost={N_TRIALS['XGBoost']}")
    print("=" * 78, flush=True)

    # Loader V6 classique (NaN imputés pour SVR et RF)
    d_classique = charger_donnees(seed=SEED, verbose=False, preserve_nan_input=False)
    X_cl = d_classique["X"].values.astype(np.float32)
    Y_cl = d_classique["Y"]
    splits = d_classique["splits"]
    tr_plus_val = np.concatenate([splits["train"], splits["val"]])

    # Loader V6 NaN natifs pour XGBoost
    d_nan = charger_donnees(seed=SEED, verbose=False, preserve_nan_input=True)
    X_nan = d_nan["X"].values.astype(np.float32)

    print(f"X classique : {X_cl.shape}  |  X NaN natifs : {X_nan.shape}")
    print(f"TRAIN+VAL = {len(tr_plus_val)} formulations, seed {SEED}\n", flush=True)

    # Lance Optuna pour chaque modèle
    for mname in ("SVR", "RF", "XGBoost"):
        print(f"\n{'=' * 78}")
        print(f"[{mname}] Optuna sur 5 cibles")
        print('=' * 78, flush=True)
        X = X_nan if mname == "XGBoost" else X_cl

        out = {"random": {}}
        t_model = time.time()
        for cible in TARGETS:
            res = optuna_one_cible(mname, cible, X, Y_cl, tr_plus_val)
            if res is not None:
                out["random"][cible] = res
        print(f"[{mname}] total {time.time()-t_model:.0f}s", flush=True)

        # Sauvegarde (écrase l'ancien Hyperparams/Best_<MODELE>.json)
        out_file = BASE / f"best_{mname}.json"
        out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                             encoding="utf-8")
        print(f"[{mname}] Sauvegarde : {out_file}")

    print("\n\n[OK] Optuna V6 terminé.\n")


if __name__ == "__main__":
    main()
