# -*- coding: utf-8 -*-
"""Agrege les metriques des 5 modeles, construit un tableau comparatif.

Lit metriques/metriques_<NOM>.json pour chaque modele, construit :
- un DataFrame synthese (R2, MAE, RMSE par cible et modele)
- un CSV pour l'article
- un affichage console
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
METRIQUES = ("R2", "MAE", "RMSE")


def charger_metriques():
    donnees = {}
    for nom in MODELES:
        f = MET / f"metriques_{nom}.json"
        if not f.exists():
            print(f"[manquant] {f}", flush=True); continue
        d = json.loads(f.read_text(encoding="utf-8"))
        donnees[nom] = d["agrege"]
    return donnees


def construire_tableau(donnees):
    lignes = []
    for cible in TARGETS:
        for nom in MODELES:
            if nom not in donnees: continue
            a = donnees[nom].get(cible, {})
            lignes.append({
                "cible": cible, "modele": nom,
                "R2_moy": a.get("R2_mean"), "R2_std": a.get("R2_std"),
                "MAE_moy": a.get("MAE_mean"), "MAE_std": a.get("MAE_std"),
                "RMSE_moy": a.get("RMSE_mean"), "RMSE_std": a.get("RMSE_std"),
                "n_test_moy": a.get("n_test_mean"),
            })
    return pd.DataFrame(lignes)


def afficher(df):
    print("=" * 95)
    print("TABLEAU COMPARATIF - 5 MODELES - MOYENNE +- ECART-TYPE SUR 5 SEEDS (TEST)")
    print("=" * 95)
    for cible in TARGETS:
        sub = df[df["cible"] == cible]
        print(f"\n--- {cible} ---")
        for _, r in sub.iterrows():
            def fmt(mean, std):
                if pd.isna(mean): return "n/a".ljust(14)
                return f"{mean:+.3f}±{std:.3f}".ljust(14)
            print(f"  {r['modele']:8s}  R2={fmt(r['R2_moy'], r['R2_std'])}  "
                  f"MAE={fmt(r['MAE_moy'], r['MAE_std'])}  "
                  f"RMSE={fmt(r['RMSE_moy'], r['RMSE_std'])}")


def main():
    donnees = charger_metriques()
    if not donnees:
        print("Aucun fichier de metriques trouve.", flush=True); return

    df = construire_tableau(donnees)
    afficher(df)

    # Tableau R2 pivot
    pivot_r2 = df.pivot(index="cible", columns="modele", values="R2_moy")
    pivot_r2 = pivot_r2.reindex(index=list(TARGETS), columns=MODELES)

    # Meilleur modele par cible
    print("\n" + "=" * 95)
    print("MEILLEUR R2 PAR CIBLE")
    print("=" * 95)
    champions = []
    for cible in TARGETS:
        ligne = pivot_r2.loc[cible].dropna()
        if len(ligne) == 0: continue
        best_modele = ligne.idxmax(); best_val = ligne.max()
        print(f"  {cible:7s}  champion : {best_modele:8s}  R2={best_val:+.3f}")
        champions.append({"Cible": cible, "Champion": best_modele, "R² champion": best_val})
    df_champions = pd.DataFrame(champions)

    # Exports .xlsx (plus lisibles que CSV)
    out_comp = MET / "comparaison_5_modeles.xlsx"
    with pd.ExcelWriter(out_comp, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Détail', index=False)
        pivot_r2.to_excel(writer, sheet_name='R² par cible-modèle')
        df_champions.to_excel(writer, sheet_name='Champions', index=False)

    out_r2 = MET / "R2_par_modele.xlsx"
    pivot_r2.to_excel(out_r2)

    print(f"\nSauvegardes :")
    print(f"  {out_comp}")
    print(f"  {out_r2}")


if __name__ == "__main__":
    main()
