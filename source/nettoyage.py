"""
Module de nettoyage des données brutes.

Ce module est responsable de la première étape du pipeline :
analyser chaque image du dossier brut et écarter celles qui sont
inutilisables (corrompues, floues, trop petites, trop volumineuses).

Pourquoi ce module est important
---------------------------------
Un dataset de mauvaise qualité produit un modèle de mauvaise qualité.
Avant toute annotation, il faut s'assurer que chaque image :
- est lisible et non corrompue,
- est suffisamment nette pour distinguer les fissures,
- a une résolution utilisable,
- ne va pas saturer la mémoire lors des étapes suivantes.

La tolérance aux images floues est volontairement configurable car
certaines fissures peu contrastées peuvent avoir une faible variance du
Laplacien sans être réellement floues.
"""

import logging
import shutil
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from source.configuration import (
    ConfigNettoyage,
    EXTENSIONS_ACCEPTEES,
)
from source.utilitaires import (
    charger_image,
    deplacer_fichier,
    lister_images,
)


logger = logging.getLogger("pipeline.nettoyage")


class ResultatNettoyage(NamedTuple):
    """Résumé des opérations de nettoyage effectuées."""
    nombre_total: int
    nombre_acceptees: int
    nombre_rejetees_corruption: int
    nombre_rejetees_flou: int
    nombre_rejetees_taille: int
    liste_acceptees: list[Path]
    liste_rejetees: list[tuple[Path, str]]


def calculer_variance_laplacien(image: np.ndarray) -> float:
    """
    Calcule la variance du Laplacien d'une image.

    Le Laplacien est un opérateur qui amplifie les bords et les détails
    fins. Une image nette contient beaucoup de bords → variance élevée.
    Une image floue a des bords estompés → variance faible.

    Cette méthode est simple, rapide et bien adaptée aux images en niveaux
    de gris ou couleur converti en gris.

    Parameters
    ----------
    image : np.ndarray
        Image source (BGR ou gris).

    Returns
    -------
    float
        Variance du Laplacien. Plus la valeur est haute, plus l'image est nette.
    """
    if len(image.shape) == 3:
        gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gris = image

    laplacien = cv2.Laplacian(gris, cv2.CV_64F)
    return float(laplacien.var())


def est_corrompue(chemin: Path) -> bool:
    """
    Vérifie si une image est corrompue en tentant de l'ouvrir avec Pillow.

    Pillow effectue une vérification plus complète qu'OpenCV, notamment
    sur les métadonnées EXIF et la structure interne du fichier.

    Parameters
    ----------
    chemin : Path
        Chemin vers le fichier image.

    Returns
    -------
    bool
        True si le fichier est corrompu ou invalide.
    """
    try:
        with Image.open(chemin) as img:
            img.verify()
        return False
    except (UnidentifiedImageError, Exception):
        return True


def nettoyer_images(
    dossier_source: Path,
    dossier_destination: Path,
    dossier_rejets: Path,
    config: ConfigNettoyage,
) -> ResultatNettoyage:
    """
    Parcourt les images du dossier source et ne garde que les valides.

    Pour chaque image :
    1. Vérifie la corruption (si activé).
    2. Vérifie la netteté via la variance du Laplacien.
    3. Vérifie la taille minimale en pixels.
    4. Vérifie la taille maximale du fichier en mégaoctets.

    Les images valides sont copiées dans dossier_destination.
    Les images invalides sont déplacées dans dossier_rejets avec
    un suffixe indiquant la raison du rejet.

    Parameters
    ----------
    dossier_source : Path
        Dossier contenant les images brutes.
    dossier_destination : Path
        Dossier de destination pour les images acceptées.
    dossier_rejets : Path
        Dossier pour les images rejetées.
    config : ConfigNettoyage
        Paramètres de nettoyage.

    Returns
    -------
    ResultatNettoyage
        Résumé des opérations effectuées.
    """
    dossier_destination.mkdir(parents=True, exist_ok=True)
    dossier_rejets.mkdir(parents=True, exist_ok=True)

    images = lister_images(dossier_source)
    logger.info(f"Images trouvées dans '{dossier_source}' : {len(images)}")

    acceptees: list[Path] = []
    rejetees: list[tuple[Path, str]] = []
    nb_corruption = 0
    nb_flou = 0
    nb_taille = 0

    for chemin in images:
        raison_rejet = _evaluer_image(chemin, config)

        if raison_rejet is None:
            chemin_dest = dossier_destination / chemin.name
            shutil.copy2(str(chemin), str(chemin_dest))
            acceptees.append(chemin_dest)
            logger.debug(f"  ✓ Acceptée : {chemin.name}")
        else:
            rejetees.append((chemin, raison_rejet))
            dossier_raison = dossier_rejets / raison_rejet.replace(" ", "_")
            deplacer_fichier(chemin, dossier_raison)
            logger.info(f"  ✗ Rejetée ({raison_rejet}) : {chemin.name}")

            if "corruption" in raison_rejet:
                nb_corruption += 1
            elif "flou" in raison_rejet:
                nb_flou += 1
            else:
                nb_taille += 1

    resultat = ResultatNettoyage(
        nombre_total=len(images),
        nombre_acceptees=len(acceptees),
        nombre_rejetees_corruption=nb_corruption,
        nombre_rejetees_flou=nb_flou,
        nombre_rejetees_taille=nb_taille,
        liste_acceptees=acceptees,
        liste_rejetees=rejetees,
    )

    logger.info(
        f"Nettoyage terminé : {len(acceptees)}/{len(images)} acceptées | "
        f"Corruption : {nb_corruption} | Flou : {nb_flou} | Taille : {nb_taille}"
    )

    return resultat


def _evaluer_image(chemin: Path, config: ConfigNettoyage) -> str | None:
    """
    Évalue une image et retourne la raison de rejet ou None si valide.

    Parameters
    ----------
    chemin : Path
        Chemin de l'image à évaluer.
    config : ConfigNettoyage
        Paramètres de nettoyage.

    Returns
    -------
    str | None
        Raison du rejet (chaîne) ou None si l'image est acceptable.
    """
    # --- Vérification taille fichier ---
    taille_mo = chemin.stat().st_size / (1024 * 1024)
    if taille_mo > config.taille_max_mo:
        return f"taille_fichier_{taille_mo:.1f}Mo"

    # --- Vérification corruption ---
    if config.verifier_corruption and est_corrompue(chemin):
        return "corruption"

    # --- Chargement OpenCV ---
    image = charger_image(chemin)
    if image is None:
        return "corruption"

    # --- Vérification taille en pixels ---
    hauteur, largeur = image.shape[:2]
    pixels_total = hauteur * largeur
    if pixels_total < config.taille_min_pixels:
        return f"trop_petite_{largeur}x{hauteur}"

    # --- Vérification netteté ---
    variance = calculer_variance_laplacien(image)
    if variance < config.seuil_flou:
        return f"flou_variance_{variance:.1f}"

    return None


def rapport_nettoyage(resultat: ResultatNettoyage) -> str:
    """
    Génère un rapport textuel du nettoyage.

    Parameters
    ----------
    resultat : ResultatNettoyage
        Résultat retourné par nettoyer_images().

    Returns
    -------
    str
        Rapport formaté multi-lignes.
    """
    taux = (
        100.0 * resultat.nombre_acceptees / resultat.nombre_total
        if resultat.nombre_total > 0
        else 0.0
    )
    lignes = [
        "=" * 60,
        "RAPPORT DE NETTOYAGE",
        "=" * 60,
        f"  Images analysées    : {resultat.nombre_total}",
        f"  Images acceptées    : {resultat.nombre_acceptees} ({taux:.1f}%)",
        f"  Images rejetées     : {len(resultat.liste_rejetees)}",
        f"    - Corruption      : {resultat.nombre_rejetees_corruption}",
        f"    - Floues          : {resultat.nombre_rejetees_flou}",
        f"    - Taille          : {resultat.nombre_rejetees_taille}",
        "=" * 60,
    ]
    return "\n".join(lignes)
