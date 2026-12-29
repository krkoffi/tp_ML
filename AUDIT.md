# Audit du TP de machine learning

Décembre 2026. Code d'origine : `TP_05.ipynb`.

## Erreur principale : étiquettes mélangées

Le TP lisait `DataFeatures.csv` (caractéristiques) et `FlowerClassification.csv` (classes), puis découpait les deux tableaux par position avec `iloc`. Les deux fichiers ne sont pas dans le même ordre : 176 lignes sur 240 ne désignent pas la même image. Huit images étaient donc apprises et évaluées avec la classe d'une autre fleur.

Les AUC de 0,89 à 1,0 obtenues d'un découpage à l'autre venaient de là. Avec les étiquettes associées par nom d'image, la même régression logistique, sur les mêmes caractéristiques et les mêmes découpages, obtient 1,0 aux dix essais. Le module joint désormais toujours les tableaux par index.

## Autres problèmes

- **Fond mal retiré.**
  - Le masque gardait tout pixel différent de (0, 0, 254) exactement. La compression JPEG déforme le fond : environ 7 % de pixels presque bleus étaient comptés comme fleur.
  - Sur une fleur blanche, le bleu moyen passait ainsi de 186 à 198.
  - Le masque tolère désormais ces écarts.
- **Ordre des fichiers aléatoire.** `os.listdir` ne garantit aucun ordre, d'où un `dataframe.csv` dans un ordre différent de `DataFeatures.csv`. Les fichiers sont maintenant triés.
- **Calcul lent.** Une double boucle Python sur chaque pixel des 240 images. Le calcul est vectorisé : 6 secondes pour tout le dossier.
- **Évaluation incomplète.**
  - L'AUC seule ne dit rien de l'erreur sur la classe minoritaire (un tiers de fleurs rouges) : l'exactitude équilibrée est ajoutée.
  - Les dix scores étaient affichés un par un, sans moyenne ni écart type.
  - Un seul modèle était essayé, sans normalisation des caractéristiques.
- **README** : modèle GitLab par défaut, jamais rempli.

## Ce qui a été fait

- Module `fleurs/` : masque, 11 caractéristiques (dont teinte, saturation, part de rouge et de jaune), quatre modèles en pipeline, comparaison par validation croisée répétée.
- Ligne de commande pour extraire, entraîner et prédire.
- Carnet réécrit : chaque correction est mesurée séparément.
- 8 tests, dont un qui vérifie le désalignement des fichiers d'origine ; intégration continue qui exécute aussi le carnet.

## Limites

- Un problème à deux classes aussi séparables ne départage pas les modèles : tous sont à moins d'un point.
- Pour aller plus loin : plus de classes (le jeu Oxford 102 Flowers dont ces images semblent issues), ou un réseau de neurones préentraîné en extracteur de caractéristiques.
- La segmentation n'est pas faite par le module : une photo brute doit d'abord être détourée.
