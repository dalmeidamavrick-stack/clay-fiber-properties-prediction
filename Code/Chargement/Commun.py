# -*- coding: utf-8 -*-
"""Module commun : constantes, chargement du dataset, phases physiques."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import Charger_dataset as loader

SEEDS = (1, 2, 3, 4, 5)
SEED_PRINCIPAL = 1

TARGETS = ("rho_d", "lambda", "Cp", "Ab", "Rc")
LOG_TARGETS = ("Ab",)   # cibles passees en log10 pour l'entrainement

MIN_TRAIN = 20
ZMAX = 6.0  # seuil Z pour les outliers

# Prefixes des 5 groupes categoriels dans le dataset
CAT_PREFIXES = ["arg_fam_", "lia_fam_", "ren_fam_", "eta_fam_", "geo_fam_"]

PARAMS_FILE = BASE / "Parametres_phases.json"
with open(PARAMS_FILE, "r", encoding="utf-8") as f:
    PARAMS_PHASES = json.load(f)


def identifier_groupes_categoriels(feature_names):
    """Retourne (num_idx, cat_groups) :
    - num_idx : indices des features numeriques
    - cat_groups : liste de (prefixe, indices colonnes one-hot)."""
    used, cat_groups = set(), []
    for prefix in CAT_PREFIXES:
        idx = [i for i, n in enumerate(feature_names) if n.startswith(prefix)]
        if idx:
            cat_groups.append((prefix, idx)); used.update(idx)
    num_idx = [i for i in range(len(feature_names)) if i not in used]
    return num_idx, cat_groups


def one_hot_vers_index(X, cat_groups):
    """Convertit les colonnes one-hot en indices (argmax par groupe)."""
    cat_indices = []
    for _, idx in cat_groups:
        oh = X[:, idx]
        cat_indices.append(np.argmax(oh, axis=1).astype(np.int64))
    return np.stack(cat_indices, axis=1)


def vec_phase(ph_dict, categories):
    """Vecteur des valeurs physiques par categorie (dans l'ordre d'apparition)."""
    out = np.zeros(len(categories), dtype=np.float32)
    moyenne = np.mean(list(ph_dict.values()))
    for i, cat in enumerate(categories):
        out[i] = ph_dict.get(cat, moyenne)
    return out


def phases_physiques(feature_names, params=PARAMS_PHASES):
    """Retourne les vecteurs rho, lambda, Cp pour argile/renfort/liant + constantes."""
    _, cat_groups = identifier_groupes_categoriels(feature_names)
    cat_names = {}
    for prefix, idx in cat_groups:
        key = prefix.rstrip("_")
        cat_names[key] = [feature_names[i].replace(prefix, "") for i in idx]

    out = {}
    key_mem = {"arg_fam": "argile", "ren_fam": "renfort", "lia_fam": "liant"}
    for prop_key, prop_param in [("rho", "rho_i"), ("lam", "lambda_i"), ("Cp", "Cp_i")]:
        out[prop_key] = {}
        for cat_key, mem_key in key_mem.items():
            if cat_key not in cat_names: continue
            out[prop_key][mem_key] = vec_phase(params[prop_param][mem_key], cat_names[cat_key])

    out["lambda_air"] = float(params["lambda_air"])
    out["Ab_k"] = float(params["Ab"]["k"])
    out["Rc_A"] = float(params["Rc"]["A"])
    out["Rc_B"] = float(params["Rc"]["B"])
    return out


def extraire_phases(X_np, feature_names):
    """Retourne (w_a, w_f, w_l, rho_a, rho_f, rho_l, lam_a, lam_f, lam_l, Cp_a, Cp_f, Cp_l) par ligne."""
    _, cat_groups = identifier_groupes_categoriels(feature_names)
    pv = phases_physiques(feature_names)

    # Indices des colonnes
    idx_fibre = feature_names.index("% fibre (%m)") if "% fibre (%m)" in feature_names else None
    idx_liant = feature_names.index("% liant (%m)") if "% liant (%m)" in feature_names else None

    wf = X_np[:, idx_fibre] / 100.0 if idx_fibre is not None else np.zeros(len(X_np))
    wl = X_np[:, idx_liant] / 100.0 if idx_liant is not None else np.zeros(len(X_np))
    wa = np.clip(1 - wf - wl, 0, 1)

    # Pour chaque groupe categoriel, identifier la classe (argmax) et prendre sa valeur phase
    group_dict = {prefix.rstrip("_"): idx for prefix, idx in cat_groups}
    def pick(prop, groupe):
        key_mem = {"arg_fam": "argile", "ren_fam": "renfort", "lia_fam": "liant"}
        mem_key = key_mem[groupe]
        idx_cols = group_dict[groupe]
        oh = X_np[:, idx_cols]
        vals = pv[prop][mem_key]
        return (oh * vals[None, :]).sum(axis=1)

    rho_a = pick("rho", "arg_fam"); rho_f = pick("rho", "ren_fam"); rho_l = pick("rho", "lia_fam")
    lam_a = pick("lam", "arg_fam"); lam_f = pick("lam", "ren_fam"); lam_l = pick("lam", "lia_fam")
    Cp_a = pick("Cp", "arg_fam"); Cp_f = pick("Cp", "ren_fam"); Cp_l = pick("Cp", "lia_fam")

    return {
        "w_a": wa, "w_f": wf, "w_l": wl,
        "rho_a": rho_a, "rho_f": rho_f, "rho_l": rho_l,
        "lam_a": lam_a, "lam_f": lam_f, "lam_l": lam_l,
        "Cp_a": Cp_a, "Cp_f": Cp_f, "Cp_l": Cp_l,
        "lambda_air": pv["lambda_air"], "Ab_k": pv["Ab_k"],
        "Rc_A": pv["Rc_A"], "Rc_B": pv["Rc_B"],
    }


def exporter_metriques_xlsx(nom_modele, tous_resultats, agg, dossier_modele,
                            seeds=SEEDS, targets=TARGETS):
    """Écrit 'metriques.xlsx' dans dossier_modele avec deux feuilles :
    - 'Résumé' : moyenne ± σ (R², MAE, RMSE) par cible sur toutes les seeds
    - 'Par seed' : valeurs détaillées par seed × cible
    """
    out = Path(dossier_modele) / "metriques.xlsx"

    resume_rows = []
    for cible in targets:
        a = agg.get(cible, {})
        resume_rows.append({
            "Cible":        cible,
            "R² moyen":     a.get("R2_mean"),
            "R² σ":         a.get("R2_std"),
            "MAE moyen":    a.get("MAE_mean"),
            "MAE σ":        a.get("MAE_std"),
            "RMSE moyen":   a.get("RMSE_mean"),
            "RMSE σ":       a.get("RMSE_std"),
            "n test moyen": a.get("n_test_mean"),
        })
    df_resume = pd.DataFrame(resume_rows)

    par_seed_rows = []
    for seed in seeds:
        for cible in targets:
            r = tous_resultats.get(seed, {}).get(cible)
            if r is None:
                par_seed_rows.append({"Seed": seed, "Cible": cible,
                                       "R²": None, "MAE": None,
                                       "RMSE": None, "n test": None})
            else:
                par_seed_rows.append({"Seed": seed, "Cible": cible,
                                       "R²": r.get("R2"), "MAE": r.get("MAE"),
                                       "RMSE": r.get("RMSE"),
                                       "n test": r.get("n_test")})
    df_par_seed = pd.DataFrame(par_seed_rows)

    with pd.ExcelWriter(out, engine='openpyxl') as writer:
        df_resume.to_excel(writer, sheet_name='Résumé', index=False)
        df_par_seed.to_excel(writer, sheet_name='Par seed', index=False)
    print(f"Export xlsx : {out}")


def charger_donnees(seed=SEED_PRINCIPAL, verbose=False, preserve_nan_input=False):
    """Charge le dataset v5 avec un seed donne.
    preserve_nan_input=True : les variables numeriques gardent leurs NaN
    (utile pour XGBoost qui gere nativement les valeurs manquantes)."""
    return loader.charger(seed=seed, verbose=verbose,
                          preserve_nan_input=preserve_nan_input)
