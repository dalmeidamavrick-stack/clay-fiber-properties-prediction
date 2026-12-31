# -*- coding: utf-8 -*-
"""Optuna V6 PGNN cible : tune uniquement les 4 poids de la loss physique.

Archi et hp optimiseur figes depuis best_MLP.json (partages avec le MLP).
Objectif : R2 val pondere w_prop (meme metrique que Optuna MLP).

4 poids libres :
- W_PHYS["lambda"] : log 1e-4 - 1e-1 (perte Wiener sur lambda)
- W_PHYS["Cp"]     : log 1e-5 - 1e-2 (perte Callister sur Cp)
- W_PHYS["Ab"]     : log 1e-5 - 1e-2 (perte Richards sur Ab)
- W_PHYS["Rc"]     : log 1e-4 - 1e-1 (perte Bouhicha sur Rc)

Note : si les 4 poids tendent vers 0, le PGNN redevient un MLP - resultat utile
(dit que la physique explicite n'apporte rien au niveau R2 sur TEST).
"""
import sys, io, os, json, time, copy
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "Chargement"))
sys.path.insert(0, str(RACINE / "PGNN"))
from Commun import (TARGETS, LOG_TARGETS, charger_donnees,
                    identifier_groupes_categoriels, one_hot_vers_index, extraire_phases)
from Architecture_pgnn import PGNN

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

N_TRIALS = int(os.environ.get("OPT_N_PGNN_V6", 20))
MAX_EPOCHS = int(os.environ.get("OPT_MAX_EPOCHS", 300))
PATIENCE = int(os.environ.get("OPT_PATIENCE", 40))
SEED = 1

W_PROP = {"rho_d": 1.0, "lambda": 1.5, "Cp": 3.0, "Ab": 3.0, "Rc": 3.0}

# HP MLP partages (archi + opt)
MLP_HP = json.loads((BASE / "Best_MLP.json").read_text(encoding="utf-8"))
LR = float(MLP_HP["lr"])
BATCH = int(MLP_HP["batch_size"])
WEIGHT_DECAY = float(MLP_HP["weight_decay"])


def transformer_log(Y_arr):
    Y = Y_arr.copy().astype(np.float64)
    for j, t in enumerate(TARGETS):
        if t in LOG_TARGETS:
            positif = Y[:, j] > 0
            Y[~positif, j] = np.nan
            Y[positif, j] = np.log10(np.maximum(Y[positif, j], 1e-30))
    return Y.astype(np.float32)


def calculer_bornes(Y_arr):
    bornes = {}
    for j, t in enumerate(TARGETS):
        col = Y_arr[:, j]; mask = ~np.isnan(col)
        if mask.sum() == 0: bornes[t] = (0.0, 1.0); continue
        vmin, vmax = float(col[mask].min()), float(col[mask].max())
        if vmax - vmin < 1e-9: vmax = vmin + 1.0
        bornes[t] = (vmin, vmax)
    return bornes


def objective_factory(data):
    X = data["X"].values.astype(np.float32)
    Y = data["Y"]
    df = data["df"] if "df" in data else None
    feature_names = data["feature_names"]
    splits = data["splits"]
    tr_plus_val = np.concatenate([splits["train"], splits["val"]])

    Y_arr = Y[list(TARGETS)].values.astype(np.float32)
    Y_log = transformer_log(Y_arr)

    num_idx, cat_groups = identifier_groupes_categoriels(feature_names)
    X_num = X[:, num_idx]
    X_cat = one_hot_vers_index(X, cat_groups)
    cat_cards = [len(g[1]) for g in cat_groups]

    # Phases physiques (fractions massiques, densites, cp, lambda...)
    ph_all = extraire_phases(X, feature_names)
    LAMBDA_AIR = float(ph_all["lambda_air"])

    rng = np.random.RandomState(SEED)
    sh = rng.permutation(len(tr_plus_val))
    nv = max(10, int(0.15 * len(tr_plus_val)))
    vi, ti = sh[:nv], sh[nv:]
    tr_idx = tr_plus_val[ti]
    va_idx = tr_plus_val[vi]

    sx = StandardScaler().fit(X_num[tr_idx])
    bornes = calculer_bornes(Y_log[tr_idx])
    y_min = np.array([bornes[t][0] for t in TARGETS], dtype=np.float32)
    y_rng = np.array([bornes[t][1] - bornes[t][0] for t in TARGETS], dtype=np.float32)
    y_min_t = torch.tensor(y_min)
    y_rng_t = torch.tensor(y_rng)
    idx_t = {t: j for j, t in enumerate(TARGETS)}

    # Calibration constantes physiques (sur TRAIN)
    Ab_k = float(ph_all["Ab_k"])
    Rc_A = float(ph_all["Rc_A"])
    Rc_B = float(ph_all["Rc_B"])

    # Phases TRAIN / VAL (tenseurs)
    def ph_to_tensor(idx):
        return {k: torch.tensor(v[idx], dtype=torch.float32)
                for k, v in ph_all.items() if isinstance(v, np.ndarray)}

    ph_tr = ph_to_tensor(tr_idx)
    ph_va = ph_to_tensor(va_idx)

    def normaliser(Y):
        out = (Y - y_min) / y_rng
        return np.clip(out, 0.0, 1.0)

    Xn_tr = torch.tensor(sx.transform(X_num[tr_idx]), dtype=torch.float32)
    Xn_va = torch.tensor(sx.transform(X_num[va_idx]), dtype=torch.float32)
    Xc_tr = torch.tensor(X_cat[tr_idx], dtype=torch.int64)
    Xc_va = torch.tensor(X_cat[va_idx], dtype=torch.int64)

    Yts = normaliser(Y_log[tr_idx]); Yvs = normaliser(Y_log[va_idx])
    mt = ~np.isnan(Y_log[tr_idx]); mv = ~np.isnan(Y_log[va_idx])
    Yts = np.where(mt, Yts, 0.0); Yvs = np.where(mv, Yvs, 0.0)
    Yt = torch.tensor(Yts, dtype=torch.float32)
    Yv = torch.tensor(Yvs, dtype=torch.float32)
    Mt = torch.tensor(mt.astype(np.float32), dtype=torch.float32)
    Mv = torch.tensor(mv.astype(np.float32), dtype=torch.float32)
    y_va_log = Y_log[va_idx]

    w_prop = torch.tensor([W_PROP[t] for t in TARGETS], dtype=torch.float32)
    w_arr = np.array([W_PROP[t] for t in TARGETS], dtype=np.float32)

    def perte_donnees(pred, y, m):
        se = (pred - y) ** 2 * m * w_prop
        denom = (m * w_prop).sum() + 1e-8
        return se.sum() / denom

    def perte_physique(pred_s, ph, W):
        pdn = pred_s * y_rng_t + y_min_t
        rho = torch.clamp(pdn[:, idx_t["rho_d"]], min=100.0)
        lam = torch.clamp(pdn[:, idx_t["lambda"]], min=0.01)
        cp = torch.clamp(pdn[:, idx_t["Cp"]], min=50.0)
        ab_log = pdn[:, idx_t["Ab"]]
        ab = torch.pow(10.0, ab_log)
        rc = torch.clamp(pdn[:, idx_t["Rc"]], min=0.0)
        dd = ph["w_a"] / ph["rho_a"] + ph["w_f"] / ph["rho_f"] + ph["w_l"] / ph["rho_l"]
        rho_mix = (ph["w_a"] + ph["w_f"] + ph["w_l"]) / torch.clamp(dd, min=1e-9)
        eps = torch.clamp(1 - rho / torch.clamp(rho_mix, min=1e-6), 0.0, 0.95)
        fa = (ph["w_a"] / ph["rho_a"]) / torch.clamp(dd, min=1e-9)
        ff = (ph["w_f"] / ph["rho_f"]) / torch.clamp(dd, min=1e-9)
        fl = (ph["w_l"] / ph["rho_l"]) / torch.clamp(dd, min=1e-9)
        lam_phys = (1 - eps) * (fa * ph["lam_a"] + ff * ph["lam_f"] + fl * ph["lam_l"]) + eps * LAMBDA_AIR
        L_wien = W["lambda"] * ((lam - lam_phys) ** 2).mean()
        cp_phys = ph["w_a"] * ph["Cp_a"] + ph["w_f"] * ph["Cp_f"] + ph["w_l"] * ph["Cp_l"]
        L_call = W["Cp"] * (((cp - cp_phys) / 100.0) ** 2).mean()
        ab_phys = Ab_k * eps * 100.0
        L_ric = W["Ab"] * (((ab - ab_phys) / 10.0) ** 2).mean()
        rc_phys = Rc_A * torch.exp(Rc_B * rho / 1000.0)
        L_bou = W["Rc"] * (((rc - rc_phys) / 5.0) ** 2).mean()
        return L_wien + L_call + L_ric + L_bou

    def objective(trial):
        W = {
            "lambda": trial.suggest_float("w_lambda", 1e-4, 1e-1, log=True),
            "Cp":     trial.suggest_float("w_Cp",     1e-5, 1e-2, log=True),
            "Ab":     trial.suggest_float("w_Ab",     1e-5, 1e-2, log=True),
            "Rc":     trial.suggest_float("w_Rc",     1e-4, 1e-1, log=True),
        }

        torch.manual_seed(SEED); np.random.seed(SEED)
        model = PGNN(Xn_tr.shape[1], cat_cards, len(TARGETS))
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5, min_lr=1e-5)

        n = len(Xn_tr)
        best = float("inf"); pc = 0; bs = None
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, BATCH):
                b = perm[i:i+BATCH]
                if len(b) < 2: continue
                pr = model(Xn_tr[b], Xc_tr[b])
                ph_b = {k: v[b] for k, v in ph_tr.items()}
                L_d = perte_donnees(pr, Yt[b], Mt[b])
                L_p = perte_physique(pr, ph_b, W)
                loss = L_d + L_p
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = perte_donnees(model(Xn_va, Xc_va), Yv, Mv).item()
            sched.step(vl)
            if vl < best - 1e-5:
                best = vl; bs = copy.deepcopy(model.state_dict()); pc = 0
            else:
                pc += 1
                if pc >= PATIENCE: break
            if ep % 10 == 9:
                trial.report(vl, ep)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        if bs: model.load_state_dict(bs)
        model.eval()
        with torch.no_grad():
            pred_norm = model(Xn_va, Xc_va).numpy()
        pred_log = pred_norm * y_rng + y_min

        r2s = []; weights = []
        for j, cible in enumerate(TARGETS):
            m = ~np.isnan(y_va_log[:, j])
            if m.sum() < 3: continue
            en_log = cible in LOG_TARGETS
            if en_log:
                yv = np.power(10.0, y_va_log[m, j])
                yp = np.power(10.0, pred_log[m, j])
            else:
                yv = y_va_log[m, j]; yp = pred_log[m, j]
            r2 = r2_score(yv, yp)
            r2s.append(r2); weights.append(w_arr[j])
        if not r2s: return -10.0
        r2s = np.array(r2s); weights = np.array(weights)
        return float(np.sum(r2s * weights) / weights.sum())

    return objective


def main():
    print("=" * 78)
    print("Optuna V6 PGNN cible : tune 4 poids W_PHYS")
    print(f"  HP partages MLP : hidden={MLP_HP['hidden']}, dp={MLP_HP['dropout']:.3f}, "
          f"lr={LR:.4f}, batch={BATCH}, bn={MLP_HP['batch_norm']}, deep={MLP_HP['head_deep']}")
    print("=" * 78, flush=True)

    t0 = time.time()
    d = charger_donnees(seed=SEED, verbose=False)
    print(f"Chargement OK - {len(d['X'])} formulations, {d['X'].shape[1]} features", flush=True)

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=30, interval_steps=10)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                 study_name="PGNN_v6_phys")

    obj = objective_factory(d)

    def cb(study, trial):
        s = trial.value if trial.value is not None else float("nan")
        p = trial.params
        print(f"  trial {trial.number:3d}  R2w={s:+.4f}  best={study.best_value:+.4f}  "
              f"W=[lam={p.get('w_lambda', 0):.4f}, Cp={p.get('w_Cp', 0):.5f}, "
              f"Ab={p.get('w_Ab', 0):.5f}, Rc={p.get('w_Rc', 0):.4f}]", flush=True)

    study.optimize(obj, n_trials=N_TRIALS, callbacks=[cb], show_progress_bar=False,
                   catch=(ValueError, RuntimeError))

    print("\n" + "=" * 78)
    print(f"Meilleur essai : R2w = {study.best_value:+.4f}")
    print(f"Poids physiques : {study.best_params}")
    print("=" * 78)

    # Fusion MLP_HP + poids physiques → best_PGNN.json complet
    best_pgnn = dict(MLP_HP)
    best_pgnn["W_PHYS"] = {
        "lambda": study.best_params["w_lambda"],
        "Cp":     study.best_params["w_Cp"],
        "Ab":     study.best_params["w_Ab"],
        "Rc":     study.best_params["w_Rc"],
    }

    out = BASE / "Best_PGNN.json"
    out.write_text(json.dumps(best_pgnn, indent=2, ensure_ascii=False, default=float),
                   encoding="utf-8")
    print(f"\nSauvegarde : {out}")
    print(f"Duree totale : {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
