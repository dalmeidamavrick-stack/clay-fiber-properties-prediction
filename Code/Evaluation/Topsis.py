# -*- coding: utf-8 -*-
"""TOPSIS par cible pour classer les 5 modèles.

4 critères par cible, poids égaux (1/4 chacun) :
- R² (benefit, à maximiser) : score passé = moy - σ (pénalisation variance)
- MAE (cost, à minimiser) : score passé = moy + σ (pénalisation variance)
- RMSE (cost, à minimiser) : score passé = moy + σ
- ε_phys (cost, à minimiser) : score passé = moy + σ

Normalisation : vector normalization standard TOPSIS (Hwang & Yoon 1981).

Correspondance cible → équation physique :
- ρ_d → Melange_rho_d
- λ → Wiener_lambda
- Cp → Callister_Cp
- Ab → Richards_Ab
- Rc → Bouhicha_Rc

Sortie : metriques/topsis_par_cible.xlsx
"""
import sys, io, json
from pathlib import Path
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
MET = RACINE / "metriques"

MODELES = ["SVR", "RF", "XGBoost", "MLP", "PGNN"]
TARGETS = ("rho_d", "lambda", "Cp", "Ab", "Rc")

# Correspondance cible → équation physique associée
EQUATION_CIBLE = {
    "rho_d":  "Melange_rho_d",
    "lambda": "Wiener_lambda",
    "Cp":     "Callister_Cp",
    "Ab":     "Richards_Ab",
    "Rc":     "Bouhicha_Rc",
}

# Poids des 4 critères TOPSIS (égaux)
POIDS = np.array([0.25, 0.25, 0.25, 0.25])  # R², MAE, RMSE, ε_phys
CRITERES = ["R²", "MAE", "RMSE", "ε_phys"]
# Sens de chaque critère : True = benefit (max), False = cost (min)
CRITERE_BENEFIT = [True, False, False, False]


def charger_metriques():
    """Charge les métriques statistiques depuis metriques_<modele>.json."""
    donnees = {}
    for nom in MODELES:
        f = MET / f"metriques_{nom}.json"
        if not f.exists():
            print(f"[manquant] {f}", flush=True); continue
        d = json.loads(f.read_text(encoding="utf-8"))
        donnees[nom] = d["agrege"]
    return donnees


def charger_residus_physiques():
    """Charge les résidus physiques 5 modèles depuis residus_physiques_5_modeles.json."""
    f = MET / "residus_physiques_5_modeles.json"
    if not f.exists():
        print(f"[manquant] {f} — lancer d'abord residus_physiques_5_modeles.py", flush=True)
        return None
    return json.loads(f.read_text(encoding="utf-8"))["agrege"]


def construire_matrice_decision(stat, phys, cible):
    """Construit la matrice de décision (modèles × 4 critères) pour une cible.

    Pour chaque modèle × critère, on retourne la valeur pénalisée par la variance :
    - R² : moy − σ (plus c'est grand, mieux c'est — benefit)
    - MAE : moy + σ (plus c'est petit, mieux c'est — cost)
    - RMSE : moy + σ (cost)
    - ε_phys : moy + σ (cost)

    Retourne : (matrice_np, modeles_valides)
    """
    eq = EQUATION_CIBLE[cible]
    lignes = []; modeles_valides = []
    for nom in MODELES:
        if nom not in stat: continue
        s = stat[nom].get(cible, {})
        p = phys.get(nom, {}).get(eq, {}) if phys else {}
        r2m = s.get("R2_mean"); r2s = s.get("R2_std", 0.0) or 0.0
        maem = s.get("MAE_mean"); maes = s.get("MAE_std", 0.0) or 0.0
        rmsem = s.get("RMSE_mean"); rmses = s.get("RMSE_std", 0.0) or 0.0
        physm = p.get("median_moy"); physs = p.get("median_std", 0.0) or 0.0

        # Validation : refuser les modèles où une métrique clé manque
        if r2m is None or maem is None or rmsem is None or physm is None:
            print(f"  [skip] {nom} / {cible}: métrique manquante", flush=True)
            continue

        r2_pen   = max(0.0, r2m - r2s)       # borne basse R² (clippée)
        mae_pen  = maem + maes               # borne haute MAE
        rmse_pen = rmsem + rmses             # borne haute RMSE
        phys_pen = physm + physs             # borne haute ε_phys

        lignes.append([r2_pen, mae_pen, rmse_pen, phys_pen])
        modeles_valides.append(nom)

    return np.array(lignes, dtype=np.float64), modeles_valides


def topsis(D, poids, benefit):
    """TOPSIS standard (Hwang & Yoon 1981).

    D : matrice de décision (n_alternatives × n_critères)
    poids : vecteur de poids (n_critères,), somme = 1
    benefit : liste bool (n_critères,) — True si critère à maximiser

    Retourne (scores, rangs, details) :
    - scores : array (n_alternatives,) dans [0, 1], plus grand = meilleur
    - rangs : array (n_alternatives,) de 1 à n, 1 = meilleur
    - details : dict avec v_norm, v_pondere, A_plus, A_moins, D_plus, D_moins
    """
    D = np.asarray(D, dtype=np.float64)
    n, m = D.shape

    # Étape 1 : vector normalization (euclidienne, standard Hwang & Yoon)
    norms = np.sqrt(np.sum(D ** 2, axis=0))
    norms = np.where(norms < 1e-12, 1e-12, norms)
    R = D / norms

    # Étape 2 : matrice pondérée
    V = R * poids

    # Étape 3 : solutions idéale et anti-idéale
    A_plus = np.where(benefit, V.max(axis=0), V.min(axis=0))
    A_moins = np.where(benefit, V.min(axis=0), V.max(axis=0))

    # Étape 4 : distances
    D_plus = np.sqrt(np.sum((V - A_plus) ** 2, axis=1))
    D_moins = np.sqrt(np.sum((V - A_moins) ** 2, axis=1))

    # Étape 5 : score
    scores = D_moins / (D_plus + D_moins + 1e-12)

    # Rangs : 1 = meilleur
    rangs = (-scores).argsort().argsort() + 1

    return scores, rangs, {
        "R_normalise": R, "V_pondere": V,
        "A_plus": A_plus, "A_moins": A_moins,
        "D_plus": D_plus, "D_moins": D_moins,
    }


def main():
    print("=" * 78)
    print("TOPSIS par cible — 5 modèles × 4 critères (R², MAE, RMSE, ε_phys)")
    print("=" * 78, flush=True)

    stat = charger_metriques()
    phys = charger_residus_physiques()
    if not stat or not phys:
        print("\n⚠ Impossible de calculer TOPSIS : métriques ou résidus manquants.")
        print("Lance d'abord :")
        print("  1. relance_v5.py (métriques statistiques)")
        print("  2. 6_comparaison/residus_physiques_5_modeles.py (résidus physiques)")
        return

    # Tableau par cible (feuilles détaillées)
    feuilles = {}
    resume_rangs = {nom: {} for nom in MODELES}

    for cible in TARGETS:
        D, modeles_valides = construire_matrice_decision(stat, phys, cible)
        if len(modeles_valides) < 2:
            print(f"\n--- {cible} --- insuffisant ({len(modeles_valides)} modèles valides)")
            continue
        scores, rangs, details = topsis(D, POIDS, CRITERE_BENEFIT)

        print(f"\n--- {cible} ---")
        for i, nom in enumerate(modeles_valides):
            print(f"  {nom:8s}  score TOPSIS = {scores[i]:.4f}   rang = {int(rangs[i])}")
            resume_rangs[nom][cible] = int(rangs[i])

        # Feuille détaillée pour cette cible
        lignes = []
        for i, nom in enumerate(modeles_valides):
            lignes.append({
                "Modèle": nom,
                "R² (pénalisé moy−σ)":    D[i, 0],
                "MAE (pénalisée moy+σ)":  D[i, 1],
                "RMSE (pénalisée moy+σ)": D[i, 2],
                "ε_phys (pénalisée moy+σ) [%]": D[i, 3],
                "D+ (distance idéale)":   details["D_plus"][i],
                "D− (distance anti-idéale)": details["D_moins"][i],
                "Score TOPSIS":           scores[i],
                "Rang":                   int(rangs[i]),
            })
        feuilles[cible] = pd.DataFrame(lignes).sort_values("Rang")

    # Feuille résumé : tableau des rangs par cible × modèle
    df_resume = pd.DataFrame(resume_rangs).T.reindex(index=MODELES, columns=list(TARGETS))
    df_resume.index.name = "Modèle"
    df_resume["Rang moyen"] = df_resume.mean(axis=1, skipna=True).round(2)
    df_resume["Nb champion"] = (df_resume[list(TARGETS)] == 1).sum(axis=1)

    print("\n" + "=" * 78)
    print("RÉSUMÉ DES RANGS TOPSIS (1 = meilleur)")
    print("=" * 78)
    print(df_resume.to_string())

    # Écriture xlsx
    out = MET / "topsis_par_cible.xlsx"
    with pd.ExcelWriter(out, engine='openpyxl') as writer:
        df_resume.to_excel(writer, sheet_name='Résumé rangs')
        for cible, df in feuilles.items():
            df.to_excel(writer, sheet_name=f'{cible}', index=False)

    print(f"\nSauvegarde : {out}")


if __name__ == "__main__":
    main()
