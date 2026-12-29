# -*- coding: utf-8 -*-
"""Bar charts comparatifs des 5 modeles pour R2, MAE, RMSE.

Pour chaque metrique, une figure avec 5 sous-graphes (layout 2-2-1) :
- une cible par sous-graphe
- 5 barres (SVR, RF, XGBoost, MLP, PGNN) + barres d'erreur (std sur 5 seeds)

Lit metriques/metriques_<NOM>.json.
"""
import sys, io, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
MET = RACINE / "metriques"
FIG = RACINE / "figures"; FIG.mkdir(exist_ok=True)

MODELES = ["SVR", "RF", "XGBoost", "MLP", "PGNN"]
COULEURS = {"SVR": "#4C72B0", "RF": "#55A868", "XGBoost": "#C44E52",
            "MLP": "#8172B2", "PGNN": "#CCB974"}
TARGETS = ("rho_d", "lambda", "Cp", "Ab", "Rc")
NOMS_LONGS = {"rho_d": "Masse volumique sèche",
              "lambda": "Conductivité thermique",
              "Cp": "Capacité thermique massique",
              "Ab": "Absorption d'eau",
              "Rc": "Résistance à la compression"}
UNITES = {"rho_d": "kg/m³", "lambda": "W/(m·K)", "Cp": "J/(kg·K)", "Ab": "%", "Rc": "MPa"}


def charger_tout():
    donnees = {}
    for nom in MODELES:
        f = MET / f"metriques_{nom}.json"
        if not f.exists(): continue
        donnees[nom] = json.loads(f.read_text(encoding="utf-8"))["agrege"]
    return donnees


def figure_metrique(nom_metrique, unites_par_cible, donnees, chemin, ylim=None):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    axes[5].axis("off")
    for i, cible in enumerate(TARGETS):
        ax = axes[i]
        noms = []; moys = []; stds = []; colors = []
        for nom in MODELES:
            a = donnees.get(nom, {}).get(cible, {})
            m = a.get(f"{nom_metrique}_mean")
            s = a.get(f"{nom_metrique}_std")
            if m is None: continue
            noms.append(nom); moys.append(m); stds.append(s or 0)
            colors.append(COULEURS[nom])
        if not noms:
            ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(NOMS_LONGS[cible]); continue
        x = np.arange(len(noms))
        bars = ax.bar(x, moys, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x); ax.set_xticklabels(noms, rotation=15, ha="right")
        ax.set_ylabel(f"{nom_metrique} [{unites_par_cible[cible]}]"
                      if nom_metrique != "R2" else "R²")
        ax.set_title(NOMS_LONGS[cible])
        ax.grid(True, axis="y", alpha=0.3)
        if ylim is not None: ax.set_ylim(ylim)
        # Annoter les valeurs au-dessus des barres
        for bar, mv in zip(bars, moys):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{mv:+.2f}" if nom_metrique == "R2" else f"{mv:.3g}",
                    ha="center", va="bottom", fontsize=9)

    fig.suptitle(f"Comparaison 5 modèles — {nom_metrique} moyen ± σ (5 seeds, TEST)",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {chemin.name}", flush=True)


def main():
    donnees = charger_tout()
    if not donnees:
        print("Aucune donnee de metriques trouvee."); return
    print("Figures de comparaison :", flush=True)
    figure_metrique("R2", {t: "-" for t in TARGETS}, donnees,
                     FIG / "comparaison_R2.png", ylim=(-0.2, 1.0))
    figure_metrique("MAE", UNITES, donnees, FIG / "comparaison_MAE.png")
    figure_metrique("RMSE", UNITES, donnees, FIG / "comparaison_RMSE.png")
    print(f"\nTotal : 3 figures sauvegardees dans {FIG}")


if __name__ == "__main__":
    main()
