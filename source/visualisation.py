"""
Module de visualisation des images et des résultats du pipeline.

Ce module fournit des fonctions pour afficher et sauvegarder des
visualisations comparatives à chaque étape du pipeline, afin de
vérifier visuellement la qualité des traitements appliqués.

Usage dans un notebook ou en mode non-interactif
-------------------------------------------------
Toutes les fonctions acceptent un paramètre `chemin_sortie` optionnel.
Si fourni, la figure est sauvegardée sur disque au lieu d'être affichée.
Cela permet d'utiliser le module en mode batch sans interface graphique.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from source.utilitaires import charger_image, lister_images

matplotlib.use("Agg")

logger = logging.getLogger("pipeline.visualisation")


def _bgr_vers_rgb(image: np.ndarray) -> np.ndarray:
    """Convertit une image BGR (OpenCV) en RGB (matplotlib)."""
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def afficher_comparaison(
    image_avant: np.ndarray,
    image_apres: np.ndarray,
    titre_avant: str = "Original",
    titre_apres: str = "Prétraité",
    chemin_sortie: Optional[Path] = None,
) -> None:
    """
    Affiche une comparaison côte-à-côte avant/après prétraitement.

    Parameters
    ----------
    image_avant : np.ndarray
        Image originale (BGR).
    image_apres : np.ndarray
        Image après prétraitement (BGR ou gris).
    titre_avant : str
        Titre de la colonne gauche.
    titre_apres : str
        Titre de la colonne droite.
    chemin_sortie : Path | None
        Si fourni, sauvegarde la figure au lieu de l'afficher.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Comparaison avant / après prétraitement", fontsize=14, fontweight="bold")

    axes[0].imshow(_bgr_vers_rgb(image_avant))
    axes[0].set_title(titre_avant, fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(_bgr_vers_rgb(image_apres) if len(image_apres.shape) == 3 else image_apres, cmap="gray" if len(image_apres.shape) == 2 else None)
    axes[1].set_title(titre_apres, fontsize=12)
    axes[1].axis("off")

    plt.tight_layout()
    _sauvegarder_ou_afficher(fig, chemin_sortie)


def afficher_patches(
    image_originale: np.ndarray,
    patches: list[np.ndarray],
    max_patches: int = 9,
    chemin_sortie: Optional[Path] = None,
) -> None:
    """
    Affiche l'image originale et une grille de patches.

    Parameters
    ----------
    image_originale : np.ndarray
        Image source entière (BGR).
    patches : list[np.ndarray]
        Liste des patches générés.
    max_patches : int
        Nombre maximal de patches à afficher dans la grille.
    chemin_sortie : Path | None
        Chemin de sauvegarde optionnel.
    """
    nb_patches = min(len(patches), max_patches)
    nb_cols = min(3, nb_patches)
    nb_lignes = (nb_patches + nb_cols - 1) // nb_cols

    fig = plt.figure(figsize=(5 * (nb_cols + 1), 5 * nb_lignes))
    fig.suptitle(f"Image originale et {nb_patches} patches", fontsize=14, fontweight="bold")

    gs = fig.add_gridspec(nb_lignes, nb_cols + 1, hspace=0.3, wspace=0.2)

    ax_original = fig.add_subplot(gs[:, 0])
    ax_original.imshow(_bgr_vers_rgb(image_originale))
    ax_original.set_title("Original", fontsize=12)
    ax_original.axis("off")

    for i in range(nb_patches):
        ligne = i // nb_cols
        colonne = (i % nb_cols) + 1
        ax = fig.add_subplot(gs[ligne, colonne])
        patch = patches[i]
        ax.imshow(_bgr_vers_rgb(patch) if len(patch.shape) == 3 else patch, cmap="gray" if len(patch.shape) == 2 else None)
        ax.set_title(f"Patch {i + 1}", fontsize=10)
        ax.axis("off")

    _sauvegarder_ou_afficher(fig, chemin_sortie)


def afficher_galerie(
    images: list[np.ndarray],
    titres: Optional[list[str]] = None,
    nb_colonnes: int = 4,
    titre_global: str = "Galerie d'images",
    chemin_sortie: Optional[Path] = None,
) -> None:
    """
    Affiche une galerie d'images en grille.

    Parameters
    ----------
    images : list[np.ndarray]
        Liste d'images à afficher (BGR ou gris).
    titres : list[str] | None
        Titres optionnels sous chaque image.
    nb_colonnes : int
        Nombre de colonnes dans la grille.
    titre_global : str
        Titre de la figure.
    chemin_sortie : Path | None
        Chemin de sauvegarde optionnel.
    """
    n = len(images)
    if n == 0:
        logger.warning("Aucune image à afficher dans la galerie.")
        return

    nb_lignes = (n + nb_colonnes - 1) // nb_colonnes
    fig, axes = plt.subplots(nb_lignes, nb_colonnes, figsize=(4 * nb_colonnes, 4 * nb_lignes))
    fig.suptitle(titre_global, fontsize=14, fontweight="bold")

    axes_plats = np.array(axes).flatten() if nb_lignes > 1 or nb_colonnes > 1 else [axes]

    for i, ax in enumerate(axes_plats):
        if i < n:
            img = images[i]
            if len(img.shape) == 3:
                ax.imshow(_bgr_vers_rgb(img))
            else:
                ax.imshow(img, cmap="gray")
            if titres and i < len(titres):
                ax.set_title(titres[i], fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    _sauvegarder_ou_afficher(fig, chemin_sortie)


def visualiser_pipeline_complet(
    dossier_brut: Path,
    dossier_traite: Path,
    dossier_sortie: Path,
    nombre_images: int = 5,
) -> None:
    """
    Génère des comparaisons avant/après pour un échantillon d'images.

    Parcourt les images disponibles dans les dossiers brut et traité,
    puis sauvegarde des figures de comparaison dans dossier_sortie.

    Parameters
    ----------
    dossier_brut : Path
        Dossier des images originales.
    dossier_traite : Path
        Dossier des images prétraitées.
    dossier_sortie : Path
        Dossier où sauvegarder les figures.
    nombre_images : int
        Nombre maximal de comparaisons à générer.
    """
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    images_brutes = lister_images(dossier_brut)[:nombre_images]

    if not images_brutes:
        logger.warning("Aucune image brute disponible pour la visualisation.")
        return

    compteur = 0
    for chemin_brut in images_brutes:
        image_avant = charger_image(chemin_brut)
        if image_avant is None:
            continue

        chemin_traite = dossier_traite / chemin_brut.stem / chemin_brut.name
        if not chemin_traite.exists():
            chemin_traite = dossier_traite / (chemin_brut.stem + ".png")
        if not chemin_traite.exists():
            chemin_traite = dossier_traite / chemin_brut.name

        if chemin_traite.exists():
            image_apres = charger_image(chemin_traite)
        else:
            image_apres = None

        chemin_fig = dossier_sortie / f"comparaison_{chemin_brut.stem}.png"

        if image_apres is not None:
            afficher_comparaison(
                image_avant, image_apres,
                titre_avant=f"Original: {chemin_brut.name}",
                titre_apres=f"Prétraité: {chemin_traite.name}",
                chemin_sortie=chemin_fig,
            )
        else:
            afficher_galerie(
                [image_avant],
                titres=[chemin_brut.name],
                chemin_sortie=chemin_fig,
            )

        compteur += 1
        logger.debug(f"  Visualisation sauvegardée : {chemin_fig.name}")

    logger.info(f"Visualisation terminée : {compteur} figure(s) générée(s)")


def _sauvegarder_ou_afficher(fig: plt.Figure, chemin: Optional[Path]) -> None:
    """Sauvegarde la figure ou l'affiche selon le contexte."""
    if chemin is not None:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(chemin), dpi=120, bbox_inches="tight")
        logger.debug(f"Figure sauvegardée : {chemin}")
    else:
        plt.show()
    plt.close(fig)
