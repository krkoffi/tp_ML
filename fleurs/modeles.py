"""Modèles candidats et comparaison par validation croisée stratifiée répétée."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELES = {
    "régression logistique": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "k plus proches voisins": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "SVM (noyau gaussien)": lambda: make_pipeline(StandardScaler(), SVC(random_state=0)),
    "forêt aléatoire": lambda: RandomForestClassifier(300, random_state=0),
}


def comparer_modeles(X: pd.DataFrame, y: pd.Series, plis: int = 5, repetitions: int = 5) -> pd.DataFrame:
    """AUC ROC et exactitude équilibrée (moyenne et écart type) de chaque modèle.

    L'exactitude équilibrée compte autant chaque classe : les fleurs rouges ne sont
    qu'un tiers du jeu, une exactitude brute les sous-estimerait."""
    cv = RepeatedStratifiedKFold(n_splits=plis, n_repeats=repetitions, random_state=42)
    lignes = []
    for nom, fabriquer in MODELES.items():
        r = cross_validate(fabriquer(), X, y, cv=cv, scoring=["roc_auc", "balanced_accuracy"])
        lignes.append({
            "modèle": nom,
            "AUC": np.mean(r["test_roc_auc"]), "AUC écart type": np.std(r["test_roc_auc"]),
            "exactitude équilibrée": np.mean(r["test_balanced_accuracy"]),
            "exactitude écart type": np.std(r["test_balanced_accuracy"]),
        })
    return pd.DataFrame(lignes).set_index("modèle").sort_values("AUC", ascending=False)
