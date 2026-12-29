"""Classification de fleurs segmentées (fond bleu) à partir de statistiques de couleur."""

from .caracteristiques import caracteristiques_image, caracteristiques_dossier, masque_fleur
from .modeles import MODELES, comparer_modeles

__all__ = ["caracteristiques_image", "caracteristiques_dossier", "masque_fleur", "MODELES", "comparer_modeles"]
