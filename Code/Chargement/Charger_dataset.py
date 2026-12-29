# -*- coding: utf-8 -*-
"""Loader v6 : imputation uniforme par 0 + drapeau manquant + partition 70-15-15
+ benchmark externe de 30 formulations.

Convention d'imputation (identique pour SVR, RF, MLP, PGNN ; XGBoost reçoit
les NaN bruts si preserve_nan_input=True) :
  - Composition (% argile, % fibre, % liant) : 0 + drapeau 'manquant_<nom>'
  - Longueur fibre (mm) : 0 + drapeau. Cas spécial Sans renfort = 0 explicite
    (drapeau à 0 : valeur physiquement nulle, pas manquante)
  - Texture (% sable, % silt) : 0 + drapeau
  - Atterberg (LL, PL, PI) : 0 + drapeau
  - Dimensions échantillon (L, l, e) : 0 + drapeau
  - Conditions d'essai (T, HR, cure) : valeurs standards labo (23 °C, 50 %, 28 j)
  - Catégorielles : one-hot

Partition :
  - 30 formulations externes (max diversité docs) mises à part
  - Reste : 70-15-15 (train / val / test)
"""
import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASET = Path(__file__).resolve().parent.parent.parent / "Dataset.xlsx"


# ================== Fractions XRD minéralogiques (v6) ==================
# 18 features intra numériques + 1 drapeau manquant_XRD.
# Inventaire complet des minéraux cités avec % >= 3 occurrences dans le corpus,
# après fusion des synonymes orthographiques.
MINERAUX_XRD = [
    "quartz",
    "kaolinite",
    "goethite",
    "illite",
    "k_feldspar",       # fusion microcline + k-feldsp + k-feldspar
    "anatase",
    "calcite",
    "muscovite",
    "balance",          # réserve XRD non identifiée (feature explicite)
    "gypsum",
    "illite_smectite",  # fusion illite/smectite + illite-smectite
    "albite",
    "hematite_goethite",
    "smectite",
    "dolomite",
    "gibbsite",
    "bassanite",
    "hematite",
]
MINERAUX_ARGILEUX = ("kaolinite", "illite", "smectite", "illite_smectite")

SYNONYMES_XRD = {
    "microcline":           "k_feldspar",
    "k-feldsp":             "k_feldspar",
    "k-feldspar":           "k_feldspar",
    "k_feldspar":           "k_feldspar",
    "feldspath potassique": "k_feldspar",
    "illite/smectite":      "illite_smectite",
    "illite-smectite":      "illite_smectite",
    "hématite/goethite":    "hematite_goethite",
    "hematite/goethite":    "hematite_goethite",
    "hematite":             "hematite",
    "hématite":             "hematite",
    "quartz":               "quartz",
    "kaolinite":            "kaolinite",
    "goethite":             "goethite",
    "illite":               "illite",
    "anatase":              "anatase",
    "calcite":              "calcite",
    "muscovite":            "muscovite",
    "balance":              "balance",
    "gypsum":               "gypsum",
    "albite":               "albite",
    "smectite":             "smectite",
    "dolomite":             "dolomite",
    "gibbsite":             "gibbsite",
    "bassanite":            "bassanite",
}

PATTERN_COMPO_CHIMIQUE = re.compile(
    r"SiO[₂2]|Al[₂2]O[₃3]|Fe[₂2]O[₃3]|FeO|MgO|CaO|K[₂2]O|Na[₂2]O|TiO[₂2]|P[₂2]O[₅5]",
    re.IGNORECASE)
PATTERN_NON_CARACTERISEE = re.compile(r"non\s*caract", re.IGNORECASE)
PATTERN_MINERAL_PCT = re.compile(r"([A-Za-zéèÉÈàÀâêîôûÂÊÎÔÛñ\-\/]+)\s+(\d+\.?\d*)\s*%")


def est_xrd_exploitable(texte):
    """Vraie si la chaîne contient au moins un couple <minéral> <%>."""
    if not isinstance(texte, str) or not texte.strip():
        return False
    if PATTERN_NON_CARACTERISEE.search(texte):
        return False
    nb_chim = len(PATTERN_COMPO_CHIMIQUE.findall(texte))
    nb_pct = len(re.findall(r"\d+\.?\d*\s*%", texte))
    if nb_chim >= 2 and nb_pct <= nb_chim:
        return False
    return bool(PATTERN_MINERAL_PCT.search(texte))


def parser_xrd(texte):
    """Retourne {mineral_canonique: pourcentage} avec balance implicite.

    Si texte non exploitable (vide, qualitatif sans %, composition chimique,
    « non caractérisée »), retourne {}.

    Sinon : extrait les minéraux + %, fusionne les synonymes, et complète
    par `balance = 100 - total` si le total détecté est strictement < 100 %.
    """
    if not est_xrd_exploitable(texte):
        return {}
    extraits = {}
    for nom_brut, pct in PATTERN_MINERAL_PCT.findall(texte):
        cle = nom_brut.strip().lower()
        if cle in SYNONYMES_XRD:
            canonique = SYNONYMES_XRD[cle]
            extraits[canonique] = extraits.get(canonique, 0.0) + float(pct)
    if not extraits:
        return {}
    total = sum(extraits.values())
    # Balance implicite : si total < 100, le manquant va dans "balance"
    if total < 100.0 - 0.5 and "balance" not in extraits:
        extraits["balance"] = 100.0 - total
    return extraits


def argile_dominante_depuis_xrd(frac_xrd):
    """Retourne la catégorie `Type d'argile` déduite des fractions XRD, par
    argmax restreint aux minéraux argileux. Si aucune argile n'est détectée,
    retourne None (le mapper retombera sur `Non caracterisee`).
    """
    argiles_detectees = {m: frac_xrd[m] for m in MINERAUX_ARGILEUX if m in frac_xrd}
    if not argiles_detectees:
        return None
    dominante = max(argiles_detectees, key=argiles_detectees.get)
    return {
        "kaolinite":       "Kaolinite",
        "illite":          "Illite",
        "smectite":        "Smectite_Montmo",
        "illite_smectite": "Smectite_Montmo",
    }.get(dominante)


# ================== Mappers de familles catégorielles ==================
def mapper_argile(v):
    if pd.isna(v): return "Non caracterisee"
    s = str(v).lower().replace("é", "e").replace("è", "e").replace("ê", "e")
    if "aucun" in s or "sans argile" in s: return "Aucun"
    if ("kaolinite/illite" in s or "kaolinite/montmorillonite" in s
        or "mont/nontronite" in s or "muscovite" in s
        or ("kaol" in s and "/" in s)):
        return "Mix"
    if "kaolinite" in s: return "Kaolinite"
    if "laterit" in s: return "Laterite"
    if "illite/smectite" in s: return "Smectite_Montmo"
    if "illite" in s: return "Illite"
    if "montmorillonite" in s or "smectite" in s: return "Smectite_Montmo"
    return "Non caracterisee"


def mapper_liant(v):
    if pd.isna(v): return "Sans liant"
    s = str(v).lower()
    if "sans liant" in s: return "Sans liant"
    if "ciment" in s or "cement" in s or "opc" in s or "cem i" in s or "cem ii" in s or "cimencam" in s: return "Ciment"
    if "chaux" in s or "nhl" in s or "platre" in s or "plâtre" in s or "pouzzolane" in s or "pumice" in s or "lime" in s: return "Liant mineral"
    if ("bio" in s or "nere" in s or "néré" in s or "tannin" in s or "cendre" in s or "potasse" in s
        or "ccr" in s or "argile" in s or "clay poz" in s or "filtrat" in s or "bagasse" in s or "parkia" in s):
        return "Bio-liant"
    return "Liant mineral"


def mapper_renfort(v):
    if pd.isna(v): return "Sans renfort"
    s = str(v).lower()
    if "sans renfort" in s: return "Sans renfort"
    if any(k in s for k in ["paille", "straw", "rice husk", "rice ball", "oryza", "wheat", "barley", "mil ", "millet", "fonio", "husks", "epis"]):
        return "Paille_cereale"
    if any(k in s for k in ["kenaf", "kénaf", "hibiscus", "lin", "linum", "typha", "chiendent", "sisal", "jute", "hemp", "chanvre"]):
        return "Fibre_longue"
    if any(k in s for k in ["coco", "coir", "coconut", "palm", "palme", "opefb", "sawdust", "sciure", "wood", "shavings", "bambou", "bamboo"]):
        return "Residu_arbore"
    if any(k in s for k in ["bagasse", "sba", "cnc", "peanut", "arachide", "pca", "cow", "bouse", "scb", "karite", "karité", "pod", "cendre", "ccr", "nere", "néré", "pumice", "sawmill"]):
        return "Bio_aggregat"
    return "Autre"


def mapper_etat(v):
    if pd.isna(v): return "Sec"
    s = str(v).lower()
    if "cycl" in s or "mbv" in s or "nordtest" in s or "33-75" in s or "50-85" in s or "iso 24353" in s: return "Cyclage_HR"
    if "humide" in s or "wet" in s or "satur" in s or "immersion" in s or "proctor" in s: return "Humide"
    if "stabilise" in s or "stabilisé" in s or "conditionne" in s or "conditionné" in s or "%hr" in s or "%rh" in s or "coupelle" in s: return "Conditionne_HR"
    return "Sec"


def mapper_geom(v):
    if pd.isna(v): return "Autre"
    s = str(v).lower()
    if "pave" in s or "pavé" in s or "parallelepiped" in s or "prisme" in s: return "Pave"
    if "cylind" in s: return "Cylindre"
    if "cube" in s: return "Cube"
    return "Autre"


MAPPERS = {
    "arg_fam":  ("Type d'argile", mapper_argile),
    "lia_fam":  ("Type de liant", mapper_liant),
    "ren_fam":  ("Type de renfort", mapper_renfort),
    "eta_fam":  ("État hydrique", mapper_etat),
    "geo_fam":  ("Géométrie", mapper_geom),
}

TARGETS_5 = {
    "rho_d":  "Densité sèche (kg/m³)",
    "lambda": "λ (W/m·K)",
    "Cp":     "Cp (J/kg·K)",
    "Ab":     "Ab (%)",
    "Rc":     "Rc (MPa)",
}

# Features numériques qui auront un drapeau manquant (0 + flag)
FEATURES_WITH_FLAG = [
    "% d'argile", "% fibre (%m)", "% liant (%m)",       # composition
    "% sable", "% silt",                                 # texture
    "LL (%)", "PL (%)", "PI (%)",                        # Atterberg
    "Longueur (cm)", "Largeur (cm)", "e (épaisseur, cm)",# dimensions échantillon
    "Longueur fibre (mm)",                               # longueur fibre (cas Sans renfort = 0 explicite)
]

N_EXTERNAL = 30
SEED_BENCHMARK = 1


def _select_benchmark_externe(df, n=N_EXTERNAL, seed=SEED_BENCHMARK, verbose=True):
    """Sélectionne n formulations représentatives pour le benchmark externe.
    Pas de contrainte 'toutes les cibles'. Chaque formulation garde ses cibles
    disponibles (1 à 5). L'évaluation par cible utilisera uniquement les
    formulations qui ont cette cible.

    Stratégie :
    - Priorité au cibles rares (Ab > Cp) pour garantir leur représentation
    - Diversité documentaire (max 2 formulations par doc)
    """
    df2 = df.copy().reset_index()  # garde l'index original dans 'index'
    df2["doc_id"] = df2["N° du document"].ffill().astype(int)

    # Pour chaque cible, formulations candidates
    cols = {k: TARGETS_5[k] for k in TARGETS_5}

    rng = np.random.RandomState(seed)
    selected = set()
    doc_counts = {}
    max_per_doc = 2

    # On tire d'abord pour les cibles rares (Ab, Cp), puis moins rares
    ordre_cibles = ["Ab", "Cp", "lambda", "Rc", "rho_d"]
    quotas = {"Ab": 15, "Cp": 15, "lambda": 25, "Rc": 25, "rho_d": 25}

    for tgt in ordre_cibles:
        col = cols[tgt]
        mask = df2[col].notna() & (~df2["index"].isin([df2.loc[i, "index"] for i in selected]))
        candidates = df2[mask]
        if len(candidates) == 0: continue
        order = rng.permutation(candidates.index.tolist())
        n_pris = 0
        for idx in order:
            if n_pris >= quotas[tgt]:
                break
            if len(selected) >= n:
                break
            doc = int(df2.loc[idx, "doc_id"])
            if doc_counts.get(doc, 0) >= max_per_doc:
                continue
            if idx in selected:
                continue
            selected.add(idx)
            doc_counts[doc] = doc_counts.get(doc, 0) + 1
            n_pris += 1

    # Complète éventuellement à n avec random
    if len(selected) < n:
        remaining = [i for i in df2.index if i not in selected]
        order = rng.permutation(remaining)
        for idx in order:
            doc = int(df2.loc[idx, "doc_id"])
            if doc_counts.get(doc, 0) >= max_per_doc + 1:
                continue
            selected.add(idx)
            doc_counts[doc] = doc_counts.get(doc, 0) + 1
            if len(selected) >= n:
                break

    # Retourne index original (dans df)
    original_idx = [df2.loc[i, "index"] for i in selected]
    if verbose:
        print(f"[Benchmark] {len(original_idx)} formulations retenues de {len(doc_counts)} documents distincts")
    return original_idx


def charger(seed=1, test_size=0.15, val_size=0.15, verbose=True, preserve_nan_input=False):
    xl = pd.ExcelFile(DATASET)
    sheet = "Données" if "Données" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(xl, sheet_name=sheet)
    df["N° du document"] = df["N° du document"].ffill()
    if verbose:
        print(f"[Load v6] Dataset : {len(df)} lignes / {df['N° du document'].nunique()} docs")

    # --- Benchmark externe mis à part AVANT tout traitement ---
    ext_idx = _select_benchmark_externe(df, n=N_EXTERNAL, seed=SEED_BENCHMARK, verbose=verbose)
    ext_idx_set = set(ext_idx)
    mask_restant = ~df.index.isin(ext_idx_set)
    df_rest = df[mask_restant].copy().reset_index(drop=True)
    df_ext = df.loc[ext_idx].copy().reset_index(drop=True)
    if verbose:
        print(f"[Partition] externe={len(df_ext)} | restant={len(df_rest)}")

    # --- Mappers catégoriels ---
    for part in [df_rest, df_ext]:
        for new_col, (src_col, func) in MAPPERS.items():
            part[new_col] = part[src_col].apply(func)

    # --- Parsing XRD + fallback argile dominante ---
    # Pour les lignes où Type d'argile est NaN (donc arg_fam="Non caracterisee"),
    # on consulte la XRD pour déterminer l'argile dominante par argmax.
    for part in [df_rest, df_ext]:
        xrd_textes = part.get("Composition XRD détaillée", pd.Series(dtype=str))
        fractions_parsees = [parser_xrd(t) if isinstance(t, str) else {} for t in xrd_textes]
        part["_xrd_parse"] = fractions_parsees
        mask_vide = part["Type d'argile"].isna()
        for i_pos, i_label in enumerate(part.index):
            if mask_vide.loc[i_label]:
                dominante = argile_dominante_depuis_xrd(fractions_parsees[i_pos])
                if dominante is not None:
                    part.at[i_label, "arg_fam"] = dominante

    def build_X(df_part):
        """Retourne X avec drapeaux manquant.
        Si preserve_nan_input=True, les variables numériques gardent leurs NaN
        (utile pour XGBoost qui gère nativement les valeurs manquantes).
        """
        X = pd.DataFrame(index=df_part.index)

        # Variables numériques avec drapeau manquant
        # Convention : 0 + drapeau par défaut, ou NaN si preserve_nan_input=True
        for c in FEATURES_WITH_FLAG:
            is_missing = df_part[c].isna().astype(int)
            X[f"manquant_{c}"] = is_missing
            if preserve_nan_input:
                X[c] = df_part[c].astype(float)
            else:
                X[c] = df_part[c].fillna(0)

        # Cas spécial Longueur fibre : Sans renfort = 0 explicite (pas manquant)
        mask_sans = df_part["ren_fam"] == "Sans renfort"
        X.loc[mask_sans, "Longueur fibre (mm)"] = 0
        X.loc[mask_sans, "manquant_Longueur fibre (mm)"] = 0

        # Conditions d'essai : standards labo (appliqué même pour XGBoost,
        # car valeurs physiques fiables et quasi-universelles en labo)
        X["Température (°C)"] = df_part["Température (°C)"].fillna(23)
        X["Humidité relative (%)"] = df_part["Humidité relative (%)"].fillna(50)
        X["t_c (durée cure, jours)"] = df_part["t_c (durée cure, jours)"].fillna(28)

        # Fractions XRD minéralogiques intra + drapeau manquant_XRD
        # (balance implicite déjà incluse dans _xrd_parse via parser_xrd)
        xrd_parsees = df_part.get("_xrd_parse", pd.Series([{}]*len(df_part),
                                                           index=df_part.index))
        for mineral in MINERAUX_XRD:
            col = f"{mineral}_intra"
            X[col] = [float(frac.get(mineral, 0.0)) for frac in xrd_parsees]
        X["manquant_XRD"] = [int(len(frac) == 0) for frac in xrd_parsees]

        # One-hot catégorielles
        for col_fam in ["arg_fam", "lia_fam", "ren_fam", "eta_fam", "geo_fam"]:
            dummies = pd.get_dummies(df_part[col_fam], prefix=col_fam, dtype=int)
            X = pd.concat([X, dummies], axis=1)

        return X

    X_rest = build_X(df_rest)
    X_ext = build_X(df_ext)

    # Align colonnes (externe peut avoir moins de modalités one-hot)
    for col in X_rest.columns:
        if col not in X_ext.columns:
            X_ext[col] = 0
    X_ext = X_ext[X_rest.columns]

    if verbose:
        print(f"[Load v6] Features : {X_rest.shape[1]} colonnes "
              f"(dont {len(FEATURES_WITH_FLAG)} drapeaux manquant)")

    # Y
    Y_rest = pd.DataFrame({tgt: df_rest[col] for tgt, col in TARGETS_5.items()})
    Y_ext = pd.DataFrame({tgt: df_ext[col] for tgt, col in TARGETS_5.items()})

    # Partition 70-15-15 sur df_rest (717)
    # 1er split : test 15% vs reste 85%
    idx_tr_val, idx_te = train_test_split(
        np.arange(len(df_rest)), test_size=test_size, random_state=seed
    )
    # 2e split : val = 15/85 du reste
    val_frac = val_size / (1 - test_size)
    idx_tr, idx_val = train_test_split(idx_tr_val, test_size=val_frac, random_state=seed)

    if verbose:
        print(f"[Partition] train={len(idx_tr)} | val={len(idx_val)} | test={len(idx_te)} | externe={len(df_ext)}")

    return {
        "X": X_rest,
        "Y": Y_rest,
        "X_externe": X_ext,
        "Y_externe": Y_ext,
        "feature_names": list(X_rest.columns),
        "target_names": list(Y_rest.columns),
        "doc_ids_rest": df_rest["N° du document"].astype(int).values,
        "doc_ids_externe": df_ext["N° du document"].astype(int).values,
        "splits": {
            "train": idx_tr,
            "val": idx_val,
            "test": idx_te,
        },
    }


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    d = charger(verbose=True)
    print(f"\n=== Vérification ===")
    print(f"X restant   : {d['X'].shape}")
    print(f"X externe   : {d['X_externe'].shape}")
    print(f"Y restant   : {d['Y'].shape}")
    print(f"Y externe   : {d['Y_externe'].shape}")
    print(f"\nEffectifs cibles — restant :")
    for t in d['target_names']:
        print(f"  {t:7s} : {d['Y'][t].notna().sum()}")
    print(f"\nEffectifs cibles — externe :")
    for t in d['target_names']:
        print(f"  {t:7s} : {d['Y_externe'][t].notna().sum()}")
    print(f"\nDocuments distincts dans externe : {len(set(d['doc_ids_externe']))}")
    print(f"Drapeaux manquant : {[c for c in d['feature_names'] if c.startswith('manquant_')]}")
