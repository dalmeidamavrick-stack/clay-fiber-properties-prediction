# ML models for property prediction of bio-based clay-fiber composites

This repository contains the code and dataset used to train and compare five machine learning models (SVR, Random Forest, XGBoost, MLP, MLP-PGNN) for the prediction of hygrothermal and mechanical properties of bio-based clay-fiber composites under tropical climate.

## Repository structure

```
.
├── README.md
├── Requirements.txt
├── .gitignore
├── Dataset.xlsx                                Dataset (747 formulations, 29 columns)
├── Hyperparams/                                Final hyperparameters (JSON)
│   ├── Best_SVR.json
│   ├── Best_RF.json
│   ├── Best_XGBoost.json
│   ├── Best_MLP.json
│   └── Best_PGNN.json
└── Code/
    ├── Chargement/
    │   ├── Commun.py                           Constants, physical phases, helpers
    │   ├── Charger_dataset.py                  Loading + 70/15/15 split + external bench
    │   └── Parametres_phases.json              Physical reference values per phase
    ├── SVR/
    │   └── Entrainement_et_evaluation.py       SVR training and evaluation (5 seeds)
    ├── RF/
    │   └── Entrainement_et_evaluation.py       Random Forest
    ├── XGBoost/
    │   └── Entrainement_et_evaluation.py       XGBoost
    ├── MLP/
    │   ├── Architecture_mlp.py                 MLP network class
    │   └── Entrainement_et_evaluation.py       Training and evaluation
    ├── PGNN/
    │   ├── Architecture_pgnn.py                PGNN network class
    │   └── Entrainement_et_evaluation.py       Training with physics-guided loss function
    ├── Optuna/
    │   ├── Optuna_svr_rf_xgb.py                Hyperparameter tuning for SVR/RF/XGBoost
    │   ├── Optuna_mlp.py                       Hyperparameter tuning for MLP
    │   └── Optuna_pgnn.py                      Hyperparameter tuning for PGNN
    └── Evaluation/
        ├── Comparaison.py                      Synthesis table R²/MAE/RMSE
        ├── Scatters.py                         Predicted vs measured scatter plots
        ├── Barres.py                           Bar charts per metric
        ├── Residus_physiques.py                Physics residuals ε_phys for the 5 models
        ├── Topsis.py                           TOPSIS composite ranking per target
        ├── Learning_curves.py                  Learning curves
        ├── Stratification.py                   Stratification by imputation quality
        └── Shap.py                             SHAP importance of input variables
```

## Dataset

- 747 formulations extracted from 100 scientific publications on bio-based clay-fiber composites in tropical environments.
- 29 columns: composition (clay, fiber, binder, sand, silt), geometry, Atterberg limits, XRD mineralogical fractions, measurement conditions, and 5 target properties.
- Partition: 30 formulations set aside as an external test bench; the remaining 717 are split 70/15/15 into TRAIN/VAL/TEST, with 5 independent seeds for variability estimation.

## Target properties

| Symbol | Property               | Unit              |
|--------|------------------------|-------------------|
| ρ_d    | Dry bulk density       | kg/m³             |
| λ      | Thermal conductivity   | W/(m·K)           |
| Cp     | Specific heat capacity | J/(kg·K)          |
| Ab     | Water absorption       | % (log10 internal)|
| Rc     | Compressive strength   | MPa               |

## Requirements

Python 3.10 or later. See `Requirements.txt` for the list of libraries used.

## Usage

Run a single model:

    python Code/SVR/Entrainement_et_evaluation.py
    python Code/RF/Entrainement_et_evaluation.py
    python Code/XGBoost/Entrainement_et_evaluation.py
    python Code/MLP/Entrainement_et_evaluation.py
    python Code/PGNN/Entrainement_et_evaluation.py

Generate comparison figures and tables:

    python Code/Evaluation/Comparaison.py
    python Code/Evaluation/Barres.py
    python Code/Evaluation/Scatters.py
    python Code/Evaluation/Residus_physiques.py
    python Code/Evaluation/Topsis.py
    python Code/Evaluation/Learning_curves.py
    python Code/Evaluation/Stratification.py
    python Code/Evaluation/Shap.py

To re-run hyperparameter tuning:

    python Code/Optuna/Optuna_svr_rf_xgb.py
    python Code/Optuna/Optuna_mlp.py
    python Code/Optuna/Optuna_pgnn.py

## Methodology (5 seeds)

For each model:

1. Hyperparameters are fixed (obtained by Optuna on the TRAIN set of the principal seed, stored in `Hyperparams/`).
2. For each seed ∈ {1, 2, 3, 4, 5}, the dataset is re-partitioned.
3. The model is trained on TRAIN+VAL, evaluated on TEST.
4. R² / MAE / RMSE metrics per target are computed in physical space.
5. Aggregation: mean ± standard deviation over the 5 seeds.

## Notes

- Classical models (SVR, RF, XGBoost) use one model per target, each with its own hyperparameters.
- Neural models (MLP, PGNN) use a single multi-output model with 5 heads sharing a common backbone.
- The only difference between MLP and PGNN is the addition of 4 physics terms (Wiener, Callister, Richards, Bouhicha) in the PGNN loss function.
