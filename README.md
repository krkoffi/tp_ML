# Classer des fleurs par leur couleur

TP de machine learning : 240 fleurs détourées sur fond bleu (`SegImg/`), deux classes (blanches à cœur jaune, rouges). On décrit chaque fleur par des statistiques de couleur, puis on compare plusieurs classifieurs.

## Démarrer

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
jupyter lab TP_05.ipynb
```

En ligne de commande :

```
python -m fleurs extraire SegImg -o caracteristiques.csv
python -m fleurs entrainer caracteristiques.csv FlowerClassification.csv     # compare 4 modèles, garde le meilleur
python -m fleurs predire modele.joblib SegImg/segmim_01559.jpg               # → rouge (100 %)
```

L'image passée à `predire` doit être détourée sur fond bleu, comme celles de `SegImg/`.

## Ce que fait le module `fleurs`

- **Masque de la fleur** tolérant à la compression JPEG : un pixel est du fond si son bleu dépasse nettement son rouge et son vert.
- **11 caractéristiques** :
  - les 6 du TP (moyenne et écart type de R, G, B) ;
  - la teinte moyenne, calculée sur le cercle des teintes ;
  - la saturation moyenne ;
  - la part de pixels rouges ;
  - la part de pixels jaunes.
- **Quatre modèles**, avec normalisation dans le pipeline :
  - régression logistique ;
  - k plus proches voisins ;
  - SVM à noyau gaussien ;
  - forêt aléatoire.
- **Validation croisée** stratifiée en 5 plis, répétée 5 fois, avec deux mesures : l'AUC ROC et l'exactitude équilibrée.

## Résultats

Régression logistique, AUC moyenne :
- TP d'origine : 0,95 ;
- après correction de l'alignement des étiquettes : 1,0.

Exactitude équilibrée :
- 6 caractéristiques, masque exact : 97,7 % ;
- 6 caractéristiques, masque tolérant : 99,4 % ;
- 11 caractéristiques : 100 %.

Le détail est dans le carnet et dans `AUDIT.md`.

## Fichiers de données

- `FlowerClassification.csv` : classe de chaque image (0 blanche, 1 rouge).
- `DataFeatures.csv` : les 6 caractéristiques fournies avec le TP (masque exact).
- `dataframe.csv` : les mêmes, recalculées dans le TP d'origine, dans l'ordre de `os.listdir` (gardé pour mémoire).
- `caracteristiques.csv` : les 11 caractéristiques du module, triées par nom d'image.

## Tests

```
pytest -q
```

Les tests et l'exécution complète du carnet tournent à chaque push.

## Licence

Code sous licence MIT, voir `LICENSE`. Les images de `SegImg/` et `image_00816.jpg` viennent du jeu de données du TP : la licence ne les couvre pas.
