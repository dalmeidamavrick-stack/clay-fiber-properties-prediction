# -*- coding: utf-8 -*-
"""Optuna V6 pour MLP multi-sortie (tronc partage + 5 tetes).

Tune les hyperparametres et quelques choix d'architecture du MLP a 71 features :
- hidden_dim : 128 / 192 / 256 / 384
- dropout : 0.1 - 0.4
- lr : log 1e-4 - 5e-3
- weight_decay : 0 / 1e-5 / 1e-4
- batch_size : 32 / 64 / 128
- emb_dim : 4 / 8
- batch_norm : oui / non
- head_deep : oui (Linear 64 + ReLU + Linear 1) / non (Linear 1 direct)

Methode :
- 1 holdout train 85 % / val 15 % sur seed 1 (comme MLP production)
- max_epochs 300, early stop 40, LR scheduler ReduceLROnPlateau
- MedianPruner par epoch pour couper les essais faibles
- 25 trials
- Objective : moyenne ponderee R2 val (poids w_prop identiques a l'entrainement)

Les memes hyperparams seront ensuite appliques au PGNN (archi identique, loss differente).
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
sys.path.insert(0, str(RACINE / "MLP"))
from Commun import TARGETS, LOG_TARGETS, charger_donnees, identifier_groupes_categoriels, one_hot_vers_index

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

N_TRIALS = int(os.environ.get("OPT_N_MLP_V6", 25))
MAX_EPOCHS = int(os.environ.get("OPT_MAX_EPOCHS", 300))
PATIENCE = int(os.environ.get("OPT_PATIENCE", 40))
SEED = 1

W_PROP = {"rho_d": 1.0, "lambda": 1.5, "Cp": 3.0, "Ab": 3.0, "Rc": 3.0}


# ---------- Architecture dynamique ----------
class MLPDyn(nn.Module):
    def __init__(self, n_num, cat_cards, n_out, hidden, dropout, emb_dim, bn, head_deep):
        super().__init__()
        self.embeds = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cat_cards])
        emb_total = emb_dim * len(cat_cards)
        layers = [nn.Linear(n_num + emb_total, hidden)]
        if bn:
            layers.append(nn.BatchNorm1d(hidden))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, hidden))
        if bn:
            layers.append(nn.BatchNorm1d(hidden))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Dropout(dropout))
        self.backbone = nn.Sequential(*layers)
        if head_deep:
            self.heads = nn.ModuleList([
                nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
                for _ in range(n_out)
            ])
        else:
            self.heads = nn.ModuleList([
                nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid()) for _ in range(n_out)
            ])

    def forward(self, x_num, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeds)]
        x = torch.cat([x_num] + embs, dim=1)
        h = self.backbone(x)
        return torch.cat([head(h) for head in self.heads], dim=1)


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
        if mask.sum() == 0:
            bornes[t] = (0.0, 1.0); continue
        vmin, vmax = float(col[mask].min()), float(col[mask].max())
        if vmax - vmin < 1e-9: vmax = vmin + 1.0
        bornes[t] = (vmin, vmax)
    return bornes


# ---------- Objective ----------
def objective_factory(data):
    X = data["X"].values.astype(np.float32)
    Y = data["Y"]
    feature_names = data["feature_names"]
    splits = data["splits"]
    tr_plus_val = np.concatenate([splits["train"], splits["val"]])

    Y_arr = Y[list(TARGETS)].values.astype(np.float32)
    Y_log = transformer_log(Y_arr)

    num_idx, cat_groups = identifier_groupes_categoriels(feature_names)
    X_num = X[:, num_idx]
    X_cat = one_hot_vers_index(X, cat_groups)
    cat_cards = [len(g[1]) for g in cat_groups]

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

    def objective(trial):
        hidden = trial.suggest_categorical("hidden", [128, 192, 256, 384])
        dropout = trial.suggest_float("dropout", 0.1, 0.4)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        wd = trial.suggest_categorical("weight_decay", [0.0, 1e-5, 1e-4])
        batch = trial.suggest_categorical("batch_size", [32, 64, 128])
        emb_dim = trial.suggest_categorical("emb_dim", [4, 8])
        bn = trial.suggest_categorical("batch_norm", [True, False])
        head_deep = trial.suggest_categorical("head_deep", [True, False])

        torch.manual_seed(SEED); np.random.seed(SEED)
        model = MLPDyn(Xn_tr.shape[1], cat_cards, len(TARGETS), hidden, dropout,
                       emb_dim, bn, head_deep)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5, min_lr=1e-5)

        def perte(pred, y, m):
            se = (pred - y) ** 2 * m * w_prop
            denom = (m * w_prop).sum() + 1e-8
            return se.sum() / denom

        n = len(Xn_tr)
        best = float("inf"); pc = 0; bs = None
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, batch):
                b = perm[i:i+batch]
                if len(b) < 2: continue
                pr = model(Xn_tr[b], Xc_tr[b])
                loss = perte(pr, Yt[b], Mt[b])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = perte(model(Xn_va, Xc_va), Yv, Mv).item()
            sched.step(vl)
            if vl < best - 1e-5:
                best = vl; bs = copy.deepcopy(model.state_dict()); pc = 0
            else:
                pc += 1
                if pc >= PATIENCE: break
            # Pruning sur val_loss tous les 10 epochs
            if ep % 10 == 9:
                trial.report(vl, ep)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        if bs: model.load_state_dict(bs)
        model.eval()
        with torch.no_grad():
            pred_norm = model(Xn_va, Xc_va).numpy()
        pred_log = pred_norm * y_rng + y_min

        # Score : moyenne ponderee R2 val par cible (poids w_prop)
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
    print("Optuna V6 MLP : tune hp + archi (BatchNorm, tete, emb_dim)")
    print("=" * 78, flush=True)

    t0 = time.time()
    d = charger_donnees(seed=SEED, verbose=False)
    print(f"Chargement OK - {len(d['X'])} formulations, {d['X'].shape[1]} features", flush=True)

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=30, interval_steps=10)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                 study_name="MLP_v6")

    obj = objective_factory(d)

    def cb(study, trial):
        s = trial.value if trial.value is not None else float("nan")
        msg = f"  trial {trial.number:3d}  R2w={s:+.4f}  best={study.best_value:+.4f}  " \
              f"[{trial.params.get('hidden', '?')}, dp={trial.params.get('dropout', 0):.2f}, " \
              f"lr={trial.params.get('lr', 0):.4f}, bn={trial.params.get('batch_norm', '?')}, " \
              f"deep={trial.params.get('head_deep', '?')}]"
        print(msg, flush=True)

    study.optimize(obj, n_trials=N_TRIALS, callbacks=[cb], show_progress_bar=False,
                   catch=(ValueError, RuntimeError))

    print("\n" + "=" * 78)
    print(f"Meilleur essai : R2w = {study.best_value:+.4f}")
    print(f"Params : {study.best_params}")
    print("=" * 78)

    out = BASE / "Best_MLP.json"
    out.write_text(json.dumps(study.best_params, indent=2, ensure_ascii=False, default=float),
                   encoding="utf-8")
    print(f"\nSauvegarde : {out}")

    # Sauvegarde PGNN (meme hp) si demande
    out_pgnn = BASE / "Best_PGNN.json"
    out_pgnn.write_text(json.dumps(study.best_params, indent=2, ensure_ascii=False, default=float),
                        encoding="utf-8")
    print(f"Sauvegarde : {out_pgnn} (hp partages)")

    print(f"\nDuree totale : {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
