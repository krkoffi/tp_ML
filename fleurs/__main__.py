"""Ligne de commande :

  python -m fleurs extraire SegImg -o caracteristiques.csv
  python -m fleurs entrainer caracteristiques.csv FlowerClassification.csv -o modele.joblib
  python -m fleurs predire modele.joblib SegImg/segmim_01559.jpg
"""

import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from .caracteristiques import caracteristiques_dossier, caracteristiques_image
from .modeles import MODELES, comparer_modeles

NOMS_CLASSES = {0: "blanche à cœur jaune", 1: "rouge"}


def charger(caracteristiques: str, classes: str):
    X = pd.read_csv(caracteristiques, index_col=0)
    y = pd.read_csv(classes, index_col=0).iloc[:, 0]
    communs = X.index.intersection(y.index)
    if len(communs) < len(X):
        print(f"attention : {len(X) - len(communs)} images sans classe ignorées", file=sys.stderr)
    return X.loc[communs], y.loc[communs]


def main(arguments=None) -> None:
    parseur = argparse.ArgumentParser(prog="python -m fleurs", description=__doc__.splitlines()[0])
    sous = parseur.add_subparsers(dest="commande", required=True)
    e = sous.add_parser("extraire", help="caractéristiques de toutes les images d'un dossier")
    e.add_argument("dossier"); e.add_argument("-o", "--sortie", default="caracteristiques.csv")
    t = sous.add_parser("entrainer", help="compare les modèles et entraîne le meilleur")
    t.add_argument("caracteristiques"); t.add_argument("classes"); t.add_argument("-o", "--sortie", default="modele.joblib")
    p = sous.add_parser("predire", help="classe d'une ou plusieurs images segmentées")
    p.add_argument("modele"); p.add_argument("images", nargs="+")
    args = parseur.parse_args(arguments)

    if args.commande == "extraire":
        df = caracteristiques_dossier(args.dossier)
        df.to_csv(args.sortie)
        print(f"{len(df)} images, {df.shape[1]} caractéristiques → {args.sortie}")
    elif args.commande == "entrainer":
        X, y = charger(args.caracteristiques, args.classes)
        resultats = comparer_modeles(X, y)
        print(resultats.round(3).to_string())
        meilleur = resultats.index[0]
        modele = MODELES[meilleur]().fit(X, y)
        joblib.dump({"modele": modele, "colonnes": list(X.columns), "nom": meilleur}, args.sortie)
        print(f"\nModèle retenu : {meilleur} → {args.sortie}")
    else:
        sauvegarde = joblib.load(args.modele)
        for chemin in args.images:
            rgb = np.array(Image.open(chemin).convert("RGB"))
            ligne = pd.DataFrame([caracteristiques_image(rgb)])[sauvegarde["colonnes"]]
            modele = sauvegarde["modele"]
            classe = int(modele.predict(ligne)[0])
            confiance = f" ({modele.predict_proba(ligne)[0][classe]:.0%})" if hasattr(modele, "predict_proba") else ""
            print(f"{chemin} : {NOMS_CLASSES.get(classe, classe)}{confiance}")


if __name__ == "__main__":
    main()
