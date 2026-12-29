import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fleurs import caracteristiques_dossier, caracteristiques_image, comparer_modeles, masque_fleur
from fleurs.__main__ import charger, main

RACINE = Path(__file__).resolve().parent.parent


def fleur_synthetique(couleur, rayon=40, taille=120):
    """Disque de couleur sur fond (0, 0, 254), passé par une compression JPEG."""
    yy, xx = np.mgrid[:taille, :taille]
    disque = (yy - taille / 2) ** 2 + (xx - taille / 2) ** 2 < rayon**2
    img = np.zeros((taille, taille, 3), np.uint8)
    img[...] = (0, 0, 254)
    img[disque] = couleur
    tampon = io.BytesIO()
    Image.fromarray(img).save(tampon, "JPEG", quality=75)
    return np.array(Image.open(tampon)), disque


def test_masque_tolerant_au_jpeg():
    img, disque = fleur_synthetique((220, 30, 40))
    exact = ~np.all(img == [0, 0, 254], axis=2)
    assert exact.mean() > disque.mean() + 0.03  # l'égalité exacte compte du fond comme fleur
    assert abs(masque_fleur(img).mean() - disque.mean()) < 0.01


def test_caracteristiques_rouge_et_jaune():
    rouge = caracteristiques_image(fleur_synthetique((220, 30, 40))[0])
    jaune = caracteristiques_image(fleur_synthetique((230, 210, 40))[0])
    assert rouge["part_rouge"] > 0.9 and rouge["part_jaune"] < 0.05
    assert jaune["part_jaune"] > 0.9 and jaune["part_rouge"] < 0.05
    assert rouge["mean_R"] > 200 and rouge["mean_B"] < 70


def test_image_sans_fleur():
    fond = np.zeros((10, 10, 3), np.uint8); fond[..., 2] = 254
    with pytest.raises(ValueError):
        caracteristiques_image(fond)


def test_dossier_trie_et_indexe(tmp_path):
    for nom, couleur in [("b", (220, 30, 40)), ("a", (230, 210, 40))]:
        Image.fromarray(fleur_synthetique(couleur)[0]).save(tmp_path / f"{nom}.jpg")
    df = caracteristiques_dossier(tmp_path)
    assert list(df.index) == ["a", "b"] and df.shape[1] == 11


def test_etiquettes_associees_par_nom(tmp_path):
    X = pd.DataFrame({"v": [1, 2, 3]}, index=["x", "y", "z"])
    y = pd.DataFrame({"classe": [1, 0, 1]}, index=["z", "x", "y"])
    X.to_csv(tmp_path / "X.csv"); y.to_csv(tmp_path / "y.csv")
    Xl, yl = charger(tmp_path / "X.csv", tmp_path / "y.csv")
    assert list(yl.loc[Xl.index]) == [0, 1, 1]


def test_fichiers_du_tp_desalignes():
    """Les deux CSV fournis n'ont pas le même ordre : un découpage par position mélange les classes."""
    X = pd.read_csv(RACINE / "DataFeatures.csv", index_col=0)
    y = pd.read_csv(RACINE / "FlowerClassification.csv", index_col=0).iloc[:, 0]
    assert (y.loc[X.index].values != y.values).sum() == 8


def test_modeles_sur_le_vrai_jeu():
    X = pd.read_csv(RACINE / "caracteristiques.csv", index_col=0)
    y = pd.read_csv(RACINE / "FlowerClassification.csv", index_col=0).iloc[:, 0].loc[X.index]
    res = comparer_modeles(X, y, plis=5, repetitions=1)
    assert res.loc["régression logistique", "AUC"] > 0.99
    assert res.loc["régression logistique", "exactitude équilibrée"] > 0.97


def test_ligne_de_commande(tmp_path, capsys):
    images = sorted((RACINE / "SegImg").glob("*.jpg"))
    classes = pd.read_csv(RACINE / "FlowerClassification.csv", index_col=0).iloc[:, 0]
    choisies = [p for p in images if classes[p.stem] == 0][:15] + [p for p in images if classes[p.stem] == 1][:15]
    dossier = tmp_path / "img"; dossier.mkdir()
    for p in choisies:
        shutil.copy(p, dossier)
    main(["extraire", str(dossier), "-o", str(tmp_path / "c.csv")])
    main(["entrainer", str(tmp_path / "c.csv"), str(RACINE / "FlowerClassification.csv"), "-o", str(tmp_path / "m.joblib")])
    main(["predire", str(tmp_path / "m.joblib"), str(choisies[0]), str(choisies[-1])])
    sortie = capsys.readouterr().out.strip().splitlines()
    assert "blanche" in sortie[-2] and "rouge" in sortie[-1]
