# -*- coding: utf-8 -*-
"""Random Forest : entrainement et evaluation sur 5 seeds (TEST).

Un modele RF par cible, hyperparametres repris de Hyperparams/Best_RF.json.
Entraine sur TRAIN+VAL, evalue sur TEST pour chaque seed.
"""
import sys, io, json, time
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
sys.path.insert(0, str(RACINE / "Chargement"))
from Commun import SEEDS, TARGETS, LOG_TARGETS, charger_donnees, exporter_metriques_xlsx

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

MET = RACINE / "metriques"; MET.mkdir(exist_ok=True)
BP = RACINE / "Hyperparams" / "Best_RF.json"
NOM_MODELE = "RF"


def prep_cible(y_raw, tr_idx, cible):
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


def entrainer_et_predire(params, X, y, tr_idx, te_idx, seed):
    p = dict(params)
    # Convertir max_features si c'est une chaine "0.3" etc.
    if isinstance(p.get("max_features"), str) and p["max_features"] not in ("sqrt", "log2"):
        try: p["max_features"] = float(p["max_features"])
        except ValueError: pass
    m = RandomForestRegressor(**p, random_state=seed, n_jobs=-1)
    m.fit(X[tr_idx], y[tr_idx])
    return m.predict(X[te_idx])


def main():
    print(f"=" * 78)
    print(f"{NOM_MODELE} : entrainement + evaluation sur {len(SEEDS)} seeds")
    print(f"=" * 78, flush=True)

    bp = json.loads(BP.read_text(encoding="utf-8"))["random"]
    tous_resultats = {s: {} for s in SEEDS}

    for seed in SEEDS:
        print(f"\n--- SEED = {seed} ---", flush=True)
        d = charger_donnees(seed=seed, verbose=False)
        X = d["X"].values.astype(np.float32); Y = d["Y"]
        splits = d["splits"]
        tr_plus_val = np.concatenate([splits["train"], splits["val"]])
        te = splits["test"]
        print(f"  TRAIN+VAL={len(tr_plus_val)} TEST={len(te)}", flush=True)
        t0 = time.time()
        for cible in TARGETS:
            if cible not in bp:
                tous_resultats[seed][cible] = None; continue
            params = bp[cible]["params"]
            y_raw = Y[cible].values.astype(np.float64)
            prep = prep_cible(y_raw, tr_plus_val, cible)
            if prep is None:
                tous_resultats[seed][cible] = None; continue
            tr, y, en_log = prep
            te_valide = np.array([i for i in te if not np.isnan(y[i])])
            if len(te_valide) < 3:
                tous_resultats[seed][cible] = None; continue
            y_pred = entrainer_et_predire(params, X, y, tr, te_valide, seed)
            if en_log:
                y_vrai = np.power(10.0, y[te_valide])
                y_pred_phys = np.power(10.0, y_pred)
            else:
                y_vrai = y[te_valide]; y_pred_phys = y_pred
            r2 = float(r2_score(y_vrai, y_pred_phys))
            mae = float(mean_absolute_error(y_vrai, y_pred_phys))
            rmse = float(np.sqrt(mean_squared_error(y_vrai, y_pred_phys)))
            tous_resultats[seed][cible] = {"R2": r2, "MAE": mae, "RMSE": rmse,
                                            "n_test": int(len(y_vrai))}
            print(f"  {cible:7s}  R2={r2:+.3f}  MAE={mae:.4g}  RMSE={rmse:.4g}  n={len(y_vrai)}",
                  flush=True)
        print(f"  seed {seed} fini en {time.time()-t0:.0f}s", flush=True)

    print("\n" + "=" * 78)
    print(f"{NOM_MODELE} - agregation sur {len(SEEDS)} seeds")
    print("=" * 78)
    agg = {}
    for cible in TARGETS:
        vals = {"R2": [], "MAE": [], "RMSE": []}
        n_test = []
        for s in SEEDS:
            r = tous_resultats[s].get(cible)
            if r is None: continue
            for k in ("R2", "MAE", "RMSE"):
                if not np.isnan(r[k]): vals[k].append(r[k])
            n_test.append(r["n_test"])
        agg[cible] = {}
        for k in ("R2", "MAE", "RMSE"):
            if vals[k]:
                agg[cible][f"{k}_mean"] = float(np.mean(vals[k]))
                agg[cible][f"{k}_std"] = float(np.std(vals[k], ddof=1))
        agg[cible]["n_test_mean"] = float(np.mean(n_test)) if n_test else None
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
