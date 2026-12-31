# -*- coding: utf-8 -*-
"""PGNN : entrainement et evaluation sur 5 seeds (TEST).

Architecture IDENTIQUE au MLP (voir architecture.py).
Seule difference : perte physique ajoutee (Wiener, Callister, Richards, Bouhicha).
"""
import sys, io, json, time, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "Chargement"))
sys.path.insert(0, str(BASE))
from Commun import (SEEDS, TARGETS, LOG_TARGETS, charger_donnees,
                    identifier_groupes_categoriels, one_hot_vers_index, extraire_phases,
                    exporter_metriques_xlsx)
from Architecture_pgnn import PGNN

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

MET = RACINE / "metriques"; MET.mkdir(exist_ok=True)
NOM_MODELE = "PGNN"

W_PROP = {"rho_d": 1.0, "lambda": 1.5, "Cp": 3.0, "Ab": 3.0, "Rc": 3.0}

# Hyperparams Optuna V6 (archi/opt partages avec MLP + W_PHYS propres au PGNN)
_HP = json.loads((RACINE / "Hyperparams" / "Best_PGNN.json").read_text(encoding="utf-8"))
LR = float(_HP["lr"])
BATCH = int(_HP["batch_size"])
WEIGHT_DECAY = float(_HP["weight_decay"])
W_PHYS = _HP.get("W_PHYS", {"lambda": 0.005, "Cp": 0.001, "Ab": 0.0005, "Rc": 0.005})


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


def entrainer(X, Y_arr_log, feature_names, tr_idx, te_idx, seed, epochs=1500, patience=80):
    torch.manual_seed(seed); np.random.seed(seed)
    num_idx, cat_groups = identifier_groupes_categoriels(feature_names)
    X_num = X[:, num_idx]; X_cat = one_hot_vers_index(X, cat_groups)
    cat_cards = [len(g[1]) for g in cat_groups]

    rng = np.random.RandomState(seed)
    sh = rng.permutation(len(tr_idx))
    nv = max(10, int(0.15 * len(tr_idx)))
    vi, ti = sh[:nv], sh[nv:]

    sx = StandardScaler().fit(X_num[tr_idx[ti]])
    bornes = calculer_bornes(Y_arr_log[tr_idx[ti]])
    y_min = np.array([bornes[t][0] for t in TARGETS], dtype=np.float32)
    y_rng = np.array([bornes[t][1] - bornes[t][0] for t in TARGETS], dtype=np.float32)

    def normaliser(Y):
        return np.clip((Y - y_min) / y_rng, 0.0, 1.0)

    Xn_tr = torch.tensor(sx.transform(X_num[tr_idx[ti]]), dtype=torch.float32)
    Xn_val = torch.tensor(sx.transform(X_num[tr_idx[vi]]), dtype=torch.float32)
    Xn_te = torch.tensor(sx.transform(X_num[te_idx]), dtype=torch.float32)
    Xc_tr = torch.tensor(X_cat[tr_idx[ti]], dtype=torch.int64)
    Xc_val = torch.tensor(X_cat[tr_idx[vi]], dtype=torch.int64)
    Xc_te = torch.tensor(X_cat[te_idx], dtype=torch.int64)

    Yts = normaliser(Y_arr_log[tr_idx[ti]]); Yvs = normaliser(Y_arr_log[tr_idx[vi]])
    mt = ~np.isnan(Y_arr_log[tr_idx[ti]]); mv = ~np.isnan(Y_arr_log[tr_idx[vi]])
    Yts = np.where(mt, Yts, 0.0); Yvs = np.where(mv, Yvs, 0.0)
    Yt = torch.tensor(Yts, dtype=torch.float32)
    Yv = torch.tensor(Yvs, dtype=torch.float32)
    Mt = torch.tensor(mt.astype(np.float32), dtype=torch.float32)
    Mv = torch.tensor(mv.astype(np.float32), dtype=torch.float32)
    w_prop = torch.tensor([W_PROP[t] for t in TARGETS], dtype=torch.float32)
    y_min_t = torch.tensor(y_min, dtype=torch.float32)
    y_rng_t = torch.tensor(y_rng, dtype=torch.float32)

    # Phases pour la perte physique
    ph_all = extraire_phases(X, feature_names)
    ph_tr = {k: torch.tensor(v[tr_idx[ti]], dtype=torch.float32)
             for k, v in ph_all.items() if isinstance(v, np.ndarray)}
    LAMBDA_AIR = float(ph_all["lambda_air"])
    Ab_k = float(ph_all["Ab_k"])
    Rc_A = float(ph_all["Rc_A"]); Rc_B = float(ph_all["Rc_B"])
    idx_t = {t: j for j, t in enumerate(TARGETS)}

    modele = PGNN(Xn_tr.shape[1], cat_cards, len(TARGETS))
    opt = torch.optim.Adam(modele.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5, min_lr=1e-5)

    def perte_donnees(pred, y, m):
        se = (pred - y) ** 2 * m * w_prop
        denom = (m * w_prop).sum() + 1e-8
        return se.sum() / denom

    def perte_physique(pred_s, ph):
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
        L_wien = W_PHYS["lambda"] * ((lam - lam_phys) ** 2).mean()
        cp_phys = ph["w_a"] * ph["Cp_a"] + ph["w_f"] * ph["Cp_f"] + ph["w_l"] * ph["Cp_l"]
        L_call = W_PHYS["Cp"] * (((cp - cp_phys) / 100.0) ** 2).mean()
        ab_phys = Ab_k * eps * 100.0
        L_ric = W_PHYS["Ab"] * (((ab - ab_phys) / 10.0) ** 2).mean()
        rc_phys = Rc_A * torch.exp(Rc_B * rho / 1000.0)
        L_bou = W_PHYS["Rc"] * (((rc - rc_phys) / 5.0) ** 2).mean()
        return L_wien + L_call + L_ric + L_bou

    n, B = len(Xn_tr), BATCH
    best, bs, pc = float("inf"), None, 0
    for ep in range(epochs):
        modele.train()
        perm = torch.randperm(n)
        for i in range(0, n, B):
            b = perm[i:i+B]
            if len(b) < 2: continue
            pr = modele(Xn_tr[b], Xc_tr[b])
            ph_b = {k: v[b] for k, v in ph_tr.items()}
            L_d = perte_donnees(pr, Yt[b], Mt[b])
            L_p = perte_physique(pr, ph_b)
            loss = L_d + L_p
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 5.0)
            opt.step()
        modele.eval()
        with torch.no_grad():
            vl = perte_donnees(modele(Xn_val, Xc_val), Yv, Mv).item()
        sched.step(vl)
        if vl < best - 1e-5:
            best = vl; bs = copy.deepcopy(modele.state_dict()); pc = 0
        else:
            pc += 1
            if pc >= patience: break
    if bs: modele.load_state_dict(bs)
    modele.eval()
    with torch.no_grad():
        ps_norm = modele(Xn_te, Xc_te).numpy()
    return ps_norm, y_min, y_rng


def main():
    print(f"=" * 78)
    print(f"{NOM_MODELE} : entrainement + evaluation sur {len(SEEDS)} seeds")
    print(f"=" * 78, flush=True)

    tous_resultats = {s: {} for s in SEEDS}
    for seed in SEEDS:
        print(f"\n--- SEED = {seed} ---", flush=True)
        d = charger_donnees(seed=seed, verbose=False)
        X = d["X"].values.astype(np.float32); Y = d["Y"]
        feature_names = d["feature_names"]
        splits = d["splits"]
        tr_plus_val = np.concatenate([splits["train"], splits["val"]])
        te = splits["test"]
        print(f"  TRAIN+VAL={len(tr_plus_val)} TEST={len(te)}", flush=True)
        Y_arr = Y[list(TARGETS)].values.astype(np.float32)
        Y_log = transformer_log(Y_arr)

        t0 = time.time()
        pred_norm, y_min, y_rng = entrainer(X, Y_log, feature_names, tr_plus_val, te, seed)
        pred_log = pred_norm * y_rng + y_min
        y_te_log = Y_log[te]

        for j, cible in enumerate(TARGETS):
            m = ~np.isnan(y_te_log[:, j])
            if m.sum() < 3:
                tous_resultats[seed][cible] = None; continue
            en_log = cible in LOG_TARGETS
            if en_log:
                y_vrai = np.power(10.0, y_te_log[m, j])
                y_pred_phys = np.power(10.0, pred_log[m, j])
            else:
                y_vrai = y_te_log[m, j]; y_pred_phys = pred_log[m, j]
            r2 = float(r2_score(y_vrai, y_pred_phys))
            mae = float(mean_absolute_error(y_vrai, y_pred_phys))
            rmse = float(np.sqrt(mean_squared_error(y_vrai, y_pred_phys)))
            tous_resultats[seed][cible] = {"R2": r2, "MAE": mae, "RMSE": rmse,
                                            "n_test": int(m.sum())}
            print(f"  {cible:7s}  R2={r2:+.3f}  MAE={mae:.4g}  RMSE={rmse:.4g}  n={int(m.sum())}",
                  flush=True)
        print(f"  seed {seed} fini en {time.time()-t0:.0f}s", flush=True)

    print("\n" + "=" * 78)
    print(f"{NOM_MODELE} - agregation sur {len(SEEDS)} seeds")
    print("=" * 78)
    agg = {}
    for cible in TARGETS:
        vals = {"R2": [], "MAE": [], "RMSE": []}
        for s in SEEDS:
            r = tous_resultats[s].get(cible)
            if r is None: continue
            for k in ("R2", "MAE", "RMSE"):
                if not np.isnan(r[k]): vals[k].append(r[k])
        agg[cible] = {}
        for k in ("R2", "MAE", "RMSE"):
            if vals[k]:
                agg[cible][f"{k}_mean"] = float(np.mean(vals[k]))
                agg[cible][f"{k}_std"] = float(np.std(vals[k], ddof=1))
        if "R2_mean" in agg[cible]:
            print(f"  {cible:7s}  R2={agg[cible]['R2_mean']:+.3f}±{agg[cible]['R2_std']:.3f}  "
                  f"MAE={agg[cible]['MAE_mean']:.4g}±{agg[cible]['MAE_std']:.4g}  "
                  f"RMSE={agg[cible]['RMSE_mean']:.4g}±{agg[cible]['RMSE_std']:.4g}")

    out_file = MET / f"metriques_{NOM_MODELE}.json"
    out_file.write_text(json.dumps({"brut": {str(s): tous_resultats[s] for s in SEEDS},
                                     "agrege": agg},
                                    indent=2, ensure_ascii=False, default=float),
                         encoding="utf-8")
    print(f"\nSauvegarde : {out_file}")
    exporter_metriques_xlsx(NOM_MODELE, tous_resultats, agg, BASE)


if __name__ == "__main__":
    main()
