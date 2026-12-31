# -*- coding: utf-8 -*-
"""Architecture PGNN dynamique : identique au MLP, charge les hp depuis Hyperparams/Best_PGNN.json.

L'archi est partagee avec le MLP (meme tronc, meme tetes, memes embeddings). Seule la
perte differe (data + physique dans entrainement_et_evaluation.py).

Hyperparams tunes par Optuna V6 sur 71 features via le MLP (equivalence d'archi).
"""
import json
from pathlib import Path
import torch
import torch.nn as nn

_BEST = Path(__file__).resolve().parent.parent / "Hyperparams" / "Best_PGNN.json"
_HP = json.loads(_BEST.read_text(encoding="utf-8"))

HIDDEN = int(_HP["hidden"])
DROPOUT = float(_HP["dropout"])
EMB_DIM = int(_HP["emb_dim"])
BATCH_NORM = bool(_HP["batch_norm"])
HEAD_DEEP = bool(_HP["head_deep"])


class PGNN(nn.Module):
    def __init__(self, n_num, cat_cards, n_out):
        super().__init__()
        self.embeds = nn.ModuleList([nn.Embedding(c, EMB_DIM) for c in cat_cards])
        emb_total = EMB_DIM * len(cat_cards)
        layers = [nn.Linear(n_num + emb_total, HIDDEN)]
        if BATCH_NORM:
            layers.append(nn.BatchNorm1d(HIDDEN))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Dropout(DROPOUT))
        layers.append(nn.Linear(HIDDEN, HIDDEN))
        if BATCH_NORM:
            layers.append(nn.BatchNorm1d(HIDDEN))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Dropout(DROPOUT))
        self.backbone = nn.Sequential(*layers)
        if HEAD_DEEP:
            self.heads = nn.ModuleList([
                nn.Sequential(nn.Linear(HIDDEN, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
                for _ in range(n_out)
            ])
        else:
            self.heads = nn.ModuleList([
                nn.Sequential(nn.Linear(HIDDEN, 1), nn.Sigmoid()) for _ in range(n_out)
            ])

    def forward(self, x_num, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeds)]
        x = torch.cat([x_num] + embs, dim=1)
        h = self.backbone(x)
        return torch.cat([head(h) for head in self.heads], dim=1)
