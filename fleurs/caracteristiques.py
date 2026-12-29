"""Extraction des caractéristiques de couleur d'une fleur détourée sur fond bleu."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

COLONNES_TP = ["mean_R", "std_R", "mean_G", "std_G", "mean_B", "std_B"]
COLONNES_HSV = ["teinte_cos", "teinte_sin", "saturation", "part_rouge", "part_jaune"]


def masque_fleur(rgb: np.ndarray, seuil: int = 80) -> np.ndarray:
    """Pixels de la fleur : tout ce qui n'est pas nettement bleu.

    Le fond vaut (0, 0, 254) avant compression, mais le JPEG le déforme : tester l'égalité
    exacte, comme dans le TP d'origine, laisse environ 7 % de pixels de fond comptés comme
    fleur. Un pixel est ici du fond si son bleu dépasse son rouge et son vert de `seuil`."""
    rgb = rgb.astype(np.int16)
    return (rgb[..., 2] - np.maximum(rgb[..., 0], rgb[..., 1])) <= seuil


def caracteristiques_image(rgb: np.ndarray, masque: np.ndarray | None = None) -> dict[str, float]:
    """Moyenne et écart type de chaque canal (les 6 caractéristiques du TP), plus la teinte
    moyenne (sur le cercle), la saturation moyenne et la part de pixels rouges et jaunes."""
    if masque is None:
        masque = masque_fleur(rgb)
    pixels = rgb[masque].astype(np.float64)
    if len(pixels) == 0:
        raise ValueError("aucun pixel de fleur trouvé")
    resultat = {}
    for i, c in enumerate("RGB"):
        resultat[f"mean_{c}"] = float(pixels[:, i].mean())
        resultat[f"std_{c}"] = float(pixels[:, i].std())
    hsv = np.array(Image.fromarray(rgb).convert("HSV"))[masque].astype(np.float64)
    angle = hsv[:, 0] / 256 * 2 * np.pi
    poids = hsv[:, 1] / 255
    resultat["teinte_cos"] = float(np.average(np.cos(angle), weights=poids + 1e-9))
    resultat["teinte_sin"] = float(np.average(np.sin(angle), weights=poids + 1e-9))
    resultat["saturation"] = float(poids.mean())
    teinte = hsv[:, 0] / 256 * 360
    colore = poids > 0.25
    resultat["part_rouge"] = float(np.mean(colore & ((teinte < 20) | (teinte > 330))))
    resultat["part_jaune"] = float(np.mean(colore & (teinte >= 35) & (teinte <= 70)))
    return resultat


def caracteristiques_dossier(dossier: str | Path, seuil: int = 80) -> pd.DataFrame:
    """Une ligne par image `.jpg` du dossier, indexée par le nom sans extension, triée."""
    lignes = {}
    for chemin in sorted(Path(dossier).glob("*.jpg")):
        rgb = np.array(Image.open(chemin).convert("RGB"))
        lignes[chemin.stem] = caracteristiques_image(rgb, masque_fleur(rgb, seuil))
    if not lignes:
        raise FileNotFoundError(f"aucune image .jpg dans {dossier}")
    return pd.DataFrame.from_dict(lignes, orient="index")[COLONNES_TP + COLONNES_HSV]
