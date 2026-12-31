# -*- coding: utf-8 -*-
"""Residus physiques sur TEST pour les 5 modeles (5 seeds).

5 equations physiques :
- Wiener (lambda)
- Callister (Cp)
- Richards (Ab)
- Bouhicha (Rc)
- Melange volumique (rho_d)  <-- nouvelle equation a posteriori

Pour chaque modele (SVR, RF, XGBoost, MLP, PGNN) et chaque seed :
- Entraine sur TRAIN+VAL
- Predit sur TEST
- Calcule les residus relatifs par equation (en %, median par seed)

Agrege : moyenne +- ecart-type (ddof=1) sur 5 seeds.
Sortie : metriques/residus_physiques_5_modeles.json + .xlsx
"""
import sys, io, json, time, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "Chargement"))
sys.path.insert(0, str(RACINE / "MLP"))
sys.path.insert(0, str(RACINE / "PGNN"))
from Commun import (SEEDS, TARGETS, LOG_TARGETS, charger_donnees,
                    identifier_groupes_categoriels, one_hot_vers_index,
                    extraire_phases)
from Architecture_mlp import MLP
from Architecture_pgnn import PGNN
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

MET = RACINE / "metriques"; MET.mkdir(exist_ok=True)
BP_SVR = RACINE / "Hyperparams" / "Best_SVR.json"
BP_RF  = RACINE / "Hyperparams" / "Best_RF.json"
BP_XGB = RACINE / "Hyperparams" / "Best_XGBoost.json"

W_PROP = {"rho_d": 1.0, "lambda": 1.5, "Cp": 3.0, "Ab": 3.0, "Rc": 3.0}
W_PHYS = {"lambda": 0.005, "Cp": 0.001, "Ab": 0.0005, "Rc": 0.005}

MODELES = ["SVR", "RF", "XGBoost", "MLP", "PGNN"]
EQUATIONS = ["Wiener_lambda", "Callister_Cp", "Richards_Ab", "Bouhicha_Rc", "Melange_rho_d"]


# ================== Préparation cibles ==================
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
        col = Y_arr[:, j]; m = ~np.isnan(col)
        if m.sum() == 0: bornes[t] = (0.0, 1.0); continue
        vmin, vmax = float(col[m].min()), float(col[m].max())
        if vmax - vmin < 1e-9: vmax = vmin + 1.0
        bornes[t] = (vmin, vmax)
    return bornes


def prep_cible_1d(y_raw, tr_idx, cible):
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


# ================== SVR/RF/XGBoost ==================
def predire_tree_based(nom, params_tous, X_train, Y, X_test, tr_plus_val, seed):
    """Retourne predictions (n_test, 5) en unite physique."""
    n_test = len(X_test)
    pred = np.full((n_test, len(TARGETS)), np.nan)
    for j, cible in enumerate(TARGETS):
        if cible not in params_tous: continue
        p = dict(params_tous[cible]["params"])
        y_raw = Y[cible].values.astype(np.float64)
        prep = prep_cible_1d(y_raw, tr_plus_val, cible)
        if prep is None: continue
        tr, y, en_log = prep

        if nom == "SVR":
            sx = StandardScaler().fit(X_train[tr])
            sy = StandardScaler().fit(y[tr].reshape(-1, 1))
            Xt = sx.transform(X_train[tr]); Xe = sx.transform(X_test)
            yt_std = sy.transform(y[tr].reshape(-1, 1)).ravel()
            m = SVR(**p); m.fit(Xt, yt_std)
            yp = sy.inverse_transform(m.predict(Xe).reshape(-1, 1)).ravel()
        elif nom == "RF":
            if isinstance(p.get("max_features"), str) and p["max_features"] not in ("sqrt", "log2"):
                try: p["max_features"] = float(p["max_features"])
                except ValueError: pass
            m = RandomForestRegressor(**p, random_state=seed, n_jobs=-1)
            m.fit(X_train[tr], y[tr])
            yp = m.predict(X_test)
        else:  # XGBoost
            m = XGBRegressor(**p, random_state=seed, n_jobs=-1, verbosity=0)
            m.fit(X_train[tr], y[tr])
            yp = m.predict(X_test)
        if en_log: yp = np.power(10.0, yp)
        pred[:, j] = yp
    return pred


# ================== MLP/PGNN ==================
def entrainer_neural(nom, X_full, Y_log_full, feature_names, tr_idx, te_idx, seed,
                     epochs=1500, patience=80):
    """Retourne predictions (n_te, 5) en unite physique."""
    torch.manual_seed(seed); np.random.seed(seed)
    num_idx, cat_groups = identifier_groupes_categoriels(feature_names)
    X_num = X_full[:, num_idx]; X_cat = one_hot_vers_index(X_full, cat_groups)
    cat_cards = [len(g[1]) for g in cat_groups]

    rng = np.random.RandomState(seed)
    sh = rng.permutation(len(tr_idx))
    nv = max(10, int(0.15 * len(tr_idx)))
    vi, ti = sh[:nv], sh[nv:]

    sx = StandardScaler().fit(X_num[tr_idx[ti]])
    bornes = calculer_bornes(Y_log_full[tr_idx[ti]])
    y_min = np.array([bornes[t][0] for t in TARGETS], dtype=np.float32)
    y_rng = np.array([bornes[t][1] - bornes[t][0] for t in TARGETS], dtype=np.float32)

    def norm(Y): return np.clip((Y - y_min) / y_rng, 0.0, 1.0)

    Xn_tr = torch.tensor(sx.transform(X_num[tr_idx[ti]]), dtype=torch.float32)
    Xn_val = torch.tensor(sx.transform(X_num[tr_idx[vi]]), dtype=torch.float32)
    Xn_te = torch.tensor(sx.transform(X_num[te_idx]), dtype=torch.float32)
    Xc_tr = torch.tensor(X_cat[tr_idx[ti]], dtype=torch.int64)
    Xc_val = torch.tensor(X_cat[tr_idx[vi]], dtype=torch.int64)
    Xc_te = torch.tensor(X_cat[te_idx], dtype=torch.int64)

    Yts = norm(Y_log_full[tr_idx[ti]]); Yvs = norm(Y_log_full[tr_idx[vi]])
    mt = ~np.isnan(Y_log_full[tr_idx[ti]]); mv = ~np.isnan(Y_log_full[tr_idx[vi]])
    Yts = np.where(mt, Yts, 0.0); Yvs = np.where(mv, Yvs, 0.0)
    Yt = torch.tensor(Yts, dtype=torch.float32)
    Yv = torch.tensor(Yvs, dtype=torch.float32)
    Mt = torch.tensor(mt.astype(np.float32), dtype=torch.float32)
    Mv = torch.tensor(mv.astype(np.float32), dtype=torch.float32)
    w_prop = torch.tensor([W_PROP[t] for t in TARGETS], dtype=torch.float32)

    if nom == "MLP":
        modele = MLP(Xn_tr.shape[1], cat_cards, len(TARGETS))
    else:
        modele = PGNN(Xn_tr.shape[1], cat_cards, len(TARGETS))
    opt = torch.optim.Adam(modele.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5, min_lr=1e-5)

    if nom == "PGNN":
        ph_all = extraire_phases(X_full, feature_names)
        ph_tr = {k: torch.tensor(v[tr_idx[ti]], dtype=torch.float32)
                 for k, v in ph_all.items() if isinstance(v, np.ndarray)}
        LAMBDA_AIR = float(ph_all["lambda_air"])
        Ab_k = float(ph_all["Ab_k"])
        Rc_A = float(ph_all["Rc_A"]); Rc_B = float(ph_all["Rc_B"])
        idx_t = {t: j for j, t in enumerate(TARGETS)}
        y_min_t = torch.tensor(y_min, dtype=torch.float32)
        y_rng_t = torch.tensor(y_rng, dtype=torch.float32)

    def perte_donnees(pred, y, m):
        se = (pred - y) ** 2 * m * w_prop
        return se.sum() / ((m * w_prop).sum() + 1e-8)

    def perte_physique(pred_s, ph):
        pdn = pred_s * y_rng_t + y_min_t
        rho = torch.clamp(pdn[:, idx_t["rho_d"]], min=100.0)
        lam = torch.clamp(pdn[:, idx_t["lambda"]], min=0.01)
        cp = torch.clamp(pdn[:, idx_t["Cp"]], min=50.0)
        ab = torch.pow(10.0, pdn[:, idx_t["Ab"]])
        rc = torch.clamp(pdn[:, idx_t["Rc"]], min=0.0)
        dd = ph["w_a"] / ph["rho_a"] + ph["w_f"] / ph["rho_f"] + ph["w_l"] / ph["rho_l"]
        rho_mix = (ph["w_a"] + ph["w_f"] + ph["w_l"]) / torch.clamp(dd, min=1e-9)
        eps = torch.clamp(1 - rho / torch.clamp(rho_mix, min=1e-6), 0.0, 0.95)
        fa = (ph["w_a"] / ph["rho_a"]) / torch.clamp(dd, min=1e-9)
        ff = (ph["w_f"] / ph["rho_f"]) / torch.clamp(dd, min=1e-9)
        fl = (ph["w_l"] / ph["rho_l"]) / torch.clamp(dd, min=1e-9)
        lam_phys = (1 - eps) * (fa * ph["lam_a"] + ff * ph["lam_f"] + fl * ph["lam_l"]) + eps * LAMBDA_AIR
        L_w = W_PHYS["lambda"] * ((lam - lam_phys) ** 2).mean()
        cp_phys = ph["w_a"] * ph["Cp_a"] + ph["w_f"] * ph["Cp_f"] + ph["w_l"] * ph["Cp_l"]
        L_c = W_PHYS["Cp"] * (((cp - cp_phys) / 100.0) ** 2).mean()
        ab_phys = Ab_k * eps * 100.0
        L_r = W_PHYS["Ab"] * (((ab - ab_phys) / 10.0) ** 2).mean()
        rc_phys = Rc_A * torch.exp(Rc_B * rho / 1000.0)
        L_b = W_PHYS["Rc"] * (((rc - rc_phys) / 5.0) ** 2).mean()
        return L_w + L_c + L_r + L_b

    n, B = len(Xn_tr), 32
    best, bs, pc = float("inf"), None, 0
    for ep in range(epochs):
        modele.train()
        perm = torch.randperm(n)
        for i in range(0, n, B):
            b = perm[i:i+B]
            if len(b) < 2: continue
            pr = modele(Xn_tr[b], Xc_tr[b])
            L_d = perte_donnees(pr, Yt[b], Mt[b])
            if nom == "PGNN":
                ph_b = {k: v[b] for k, v in ph_tr.items()}
                loss = L_d + perte_physique(pr, ph_b)
            else:
                loss = L_d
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
    pred_log = ps_norm * y_rng + y_min
    pred_phys = pred_log.copy()
    for j, t in enumerate(TARGETS):
        if t in LOG_TARGETS:
            pred_phys[:, j] = np.power(10.0, pred_log[:, j])
    return pred_phys


# ================== Résidus physiques ==================
def calculer_residus(pred_phys, phases_te):
    """Calcule les 5 résidus relatifs en % pour chaque échantillon."""
    idx = {t: j for j, t in enumerate(TARGETS)}
    rho = np.clip(pred_phys[:, idx["rho_d"]], 100, None)
    lam = np.clip(pred_phys[:, idx["lambda"]], 0.01, None)
    cp = np.clip(pred_phys[:, idx["Cp"]], 50, None)
    ab = pred_phys[:, idx["Ab"]]
    rc = np.clip(pred_phys[:, idx["Rc"]], 0, None)

    wa = phases_te["w_a"]; wf = phases_te["w_f"]; wl = phases_te["w_l"]
    ra = phases_te["rho_a"]; rf = phases_te["rho_f"]; rl = phases_te["rho_l"]
    la_ = phases_te["lam_a"]; lf = phases_te["lam_f"]; ll = phases_te["lam_l"]
    ca = phases_te["Cp_a"]; cf = phases_te["Cp_f"]; cl = phases_te["Cp_l"]
    LAMBDA_AIR = phases_te["lambda_air"]
    Ab_k = phases_te["Ab_k"]; Rc_A = phases_te["Rc_A"]; Rc_B = phases_te["Rc_B"]

    dd = wa / np.maximum(ra, 1e-6) + wf / np.maximum(rf, 1e-6) + wl / np.maximum(rl, 1e-6)
    rho_mix = (wa + wf + wl) / np.maximum(dd, 1e-9)
    eps = np.clip(1 - rho / np.maximum(rho_mix, 1e-6), 0.0, 0.95)
    fa = (wa / np.maximum(ra, 1e-6)) / np.maximum(dd, 1e-9)
    ff = (wf / np.maximum(rf, 1e-6)) / np.maximum(dd, 1e-9)
    fl = (wl / np.maximum(rl, 1e-6)) / np.maximum(dd, 1e-9)

    lam_phys = (1 - eps) * (fa * la_ + ff * lf + fl * ll) + eps * LAMBDA_AIR
    cp_phys = wa * ca + wf * cf + wl * cl
    ab_phys = Ab_k * eps * 100.0
    rc_phys = Rc_A * np.exp(Rc_B * rho / 1000.0)
    # Nouvelle équation : mélange volumique pour ρ_d
    # Comparaison entre densité prédite et densité théorique par loi de mélange

    return {
        "Wiener_lambda":  np.abs(lam - lam_phys) / np.maximum(np.abs(lam_phys), 1e-6) * 100,
        "Callister_Cp":   np.abs(cp - cp_phys) / np.maximum(np.abs(cp_phys), 1e-6) * 100,
        "Richards_Ab":    np.abs(ab - ab_phys) / np.maximum(np.abs(ab_phys), 1e-6) * 100,
        "Bouhicha_Rc":    np.abs(rc - rc_phys) / np.maximum(np.abs(rc_phys), 1e-6) * 100,
        "Melange_rho_d":  np.abs(rho - rho_mix) / np.maximum(np.abs(rho_mix), 1e-6) * 100,
    }


# ================== MAIN ==================
def main():
    print("=" * 78)
    print(f"Residus physiques 5 modeles x 5 seeds (5 equations)")
    print("=" * 78, flush=True)

    bp_svr = json.loads(BP_SVR.read_text(encoding='utf-8'))["random"]
    bp_rf  = json.loads(BP_RF.read_text(encoding='utf-8'))["random"]
    bp_xgb = json.loads(BP_XGB.read_text(encoding='utf-8'))["random"]

    tous = {m: {eq: [] for eq in EQUATIONS} for m in MODELES}

    for seed in SEEDS:
        print(f"\n--- SEED = {seed} ---", flush=True)
        d = charger_donnees(seed=seed, verbose=False)
        d_nan = charger_donnees(seed=seed, verbose=False, preserve_nan_input=True)
        X = d["X"].values.astype(np.float32); Y = d["Y"]
        X_nan = d_nan["X"].values.astype(np.float32)
        feature_names = d["feature_names"]
        tr_plus_val = np.concatenate([d["splits"]["train"], d["splits"]["val"]])
        te = d["splits"]["test"]

        # Phases pour TEST
        phases_all = extraire_phases(X, feature_names)
        phases_te = {k: v[te] for k, v in phases_all.items() if isinstance(v, np.ndarray)}
        phases_te["lambda_air"] = phases_all["lambda_air"]
        phases_te["Ab_k"] = phases_all["Ab_k"]
        phases_te["Rc_A"] = phases_all["Rc_A"]
        phases_te["Rc_B"] = phases_all["Rc_B"]

        # Y_log pour neural
        Y_arr = Y[list(TARGETS)].values.astype(np.float32)
        Y_log = transformer_log(Y_arr)

        for nom in MODELES:
            t0 = time.time()
            if nom == "SVR":
                pred = predire_tree_based("SVR", bp_svr, X, Y, X[te], tr_plus_val, seed)
            elif nom == "RF":
                pred = predire_tree_based("RF", bp_rf, X, Y, X[te], tr_plus_val, seed)
            elif nom == "XGBoost":
                pred = predire_tree_based("XGBoost", bp_xgb, X_nan, Y, X_nan[te], tr_plus_val, seed)
            else:  # MLP ou PGNN
                pred = entrainer_neural(nom, X, Y_log, feature_names, tr_plus_val, te, seed)
            res = calculer_residus(pred, phases_te)
            for eq in EQUATIONS:
                med = float(np.nanmedian(res[eq]))
                tous[nom][eq].append(med)
            print(f"  [{nom:8s}] fini en {time.time()-t0:4.0f}s   "
                  + "  ".join(f"{eq[:5]}={tous[nom][eq][-1]:6.1f}%" for eq in EQUATIONS),
                  flush=True)

    # Agregation
    print("\n" + "=" * 78)
    print("RESIDUS MEDIANS - MOYENNE ± σ (ddof=1) SUR 5 SEEDS")
    print("=" * 78)
    agg = {}
    for nom in MODELES:
        agg[nom] = {}
        for eq in EQUATIONS:
            vals = tous[nom][eq]
            m = float(np.mean(vals)); s = float(np.std(vals, ddof=1))
            agg[nom][eq] = {"median_moy": m, "median_std": s}
            print(f"  [{nom:8s}] {eq:14s} = {m:7.2f} ± {s:5.2f} %")

    # Sauvegarde JSON
    out_json = MET / "residus_physiques_5_modeles.json"
    out_json.write_text(json.dumps({"brut": tous, "agrege": agg},
                                     indent=2, ensure_ascii=False, default=float),
                         encoding="utf-8")

    # Sauvegarde xlsx (tableau lisible)
    rows = []
    for eq in EQUATIONS:
        row = {"Équation": eq}
        for nom in MODELES:
            m = agg[nom][eq]["median_moy"]
            s = agg[nom][eq]["median_std"]
            row[nom] = f"{m:.2f} ± {s:.2f}"
        rows.append(row)
    df = pd.DataFrame(rows)
    out_xlsx = MET / "residus_physiques_5_modeles.xlsx"
    with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Résidus médians (5 seeds)', index=False)

    print(f"\nSauvegarde : {out_json}")
    print(f"Sauvegarde : {out_xlsx}")


if __name__ == "__main__":
    main()
