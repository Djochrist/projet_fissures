"""
Module utilitaires : fonctions transversales partagées par tous les modules.

Ce module regroupe les fonctions génériques réutilisables :
- configuration du système de logs,
- création de répertoires,
- chargement d'images sécurisé,
- calcul de la taille d'un dossier,
- formatage d'informations diverses.
"""

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from source.configuration import DOSSIER_JOURNAUX, EXTENSIONS_ACCEPTEES


def configurer_journalisation(
    nom_journal: str = "pipeline",
    niveau: int = logging.INFO,
    dossier: Optional[Path] = None,
) -> logging.Logger:
    """
    Configure et retourne un logger avec sortie console et fichier.

    Parameters
    ----------
    nom_journal : str
        Nom du logger (apparaît dans les messages).
    niveau : int
        Niveau de log (logging.DEBUG, logging.INFO, etc.).
    dossier : Path | None
        Dossier où écrire le fichier de log.
        Si None, utilise DOSSIER_JOURNAUX défini en configuration.

    Returns
    -------
    logging.Logger
        Logger configuré.
    """
    dossier_log = dossier or DOSSIER_JOURNAUX
    dossier_log.mkdir(parents=True, exist_ok=True)

    horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
    chemin_fichier = dossier_log / f"{nom_journal}_{horodatage}.log"

    logger = logging.getLogger(nom_journal)
    logger.setLevel(niveau)

    if logger.handlers:
        logger.handlers.clear()

    formateur = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    gestionnaire_console = logging.StreamHandler()
    gestionnaire_console.setLevel(niveau)
    gestionnaire_console.setFormatter(formateur)

    gestionnaire_fichier = logging.FileHandler(chemin_fichier, encoding="utf-8")
    gestionnaire_fichier.setLevel(niveau)
    gestionnaire_fichier.setFormatter(formateur)

    logger.addHandler(gestionnaire_console)
    logger.addHandler(gestionnaire_fichier)

    return logger


def creer_dossiers(dossiers: list[Path]) -> None:
    """
    Crée une liste de dossiers s'ils n'existent pas.

    Parameters
    ----------
    dossiers : list[Path]
        Liste des chemins à créer.
    """
    for dossier in dossiers:
        dossier.mkdir(parents=True, exist_ok=True)


def lister_images(dossier: Path) -> list[Path]:
    """
    Liste toutes les images valides dans un dossier (non récursif).

    Seules les extensions définies dans EXTENSIONS_ACCEPTEES sont retournées.

    Parameters
    ----------
    dossier : Path
        Dossier à parcourir.

    Returns
    -------
    list[Path]
        Liste triée des chemins d'images trouvées.
    """
    if not dossier.exists():
        return []
    return sorted(
        f for f in dossier.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS_ACCEPTEES
    )


def charger_image(chemin: Path) -> Optional[np.ndarray]:
    """
    Charge une image depuis le disque de manière sécurisée.

    Utilise OpenCV avec gestion des erreurs. Retourne None si le
    chargement échoue (fichier corrompu, format inconnu, etc.).

    Parameters
    ----------
    chemin : Path
        Chemin vers le fichier image.

    Returns
    -------
    np.ndarray | None
        Image sous forme de tableau NumPy (BGR) ou None en cas d'échec.
    """
    try:
        image = cv2.imread(str(chemin))
        if image is None:
            return None
        return image
    except Exception:
        return None


def sauvegarder_image(
    image: np.ndarray,
    chemin: Path,
    qualite_jpg: int = 95,
) -> bool:
    """
    Sauvegarde une image sur le disque.

    Parameters
    ----------
    image : np.ndarray
        Image à sauvegarder (BGR, uint8 ou float32 [0,1]).
    chemin : Path
        Chemin de destination (l'extension détermine le format).
    qualite_jpg : int
        Qualité JPEG si applicable (1-100).

    Returns
    -------
    bool
        True si la sauvegarde a réussi, False sinon.
    """
    chemin.parent.mkdir(parents=True, exist_ok=True)

    if image.dtype == np.float32 or image.dtype == np.float64:
        image_sauvegarde = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    else:
        image_sauvegarde = image

    params: list[int] = []
    if chemin.suffix.lower() in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, qualite_jpg]

    try:
        success = cv2.imwrite(str(chemin), image_sauvegarde, params)
        return success
    except Exception:
        return False


def taille_dossier_mo(dossier: Path) -> float:
    """
    Calcule la taille totale d'un dossier en mégaoctets.

    Parameters
    ----------
    dossier : Path
        Dossier à mesurer.

    Returns
    -------
    float
        Taille en mégaoctets.
    """
    if not dossier.exists():
        return 0.0
    total = sum(f.stat().st_size for f in dossier.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def deplacer_fichier(source: Path, destination: Path) -> bool:
    """
    Déplace un fichier vers un dossier de destination.

    Si un fichier du même nom existe déjà, un suffixe numérique est ajouté.

    Parameters
    ----------
    source : Path
        Chemin du fichier source.
    destination : Path
        Dossier de destination (pas le chemin complet du fichier).

    Returns
    -------
    bool
        True si le déplacement a réussi.
    """
    destination.mkdir(parents=True, exist_ok=True)
    chemin_dest = destination / source.name

    if chemin_dest.exists():
        compteur = 1
        while chemin_dest.exists():
            chemin_dest = destination / f"{source.stem}_{compteur}{source.suffix}"
            compteur += 1

    try:
        shutil.move(str(source), str(chemin_dest))
        return True
    except Exception:
        return False


def nom_patch(image_originale: Path, ligne: int, colonne: int, extension: str = ".png") -> str:
    """
    Génère un nom de fichier cohérent pour un patch.

    Convention : <nom_original>_patch_L<ligne>_C<colonne><extension>

    Parameters
    ----------
    image_originale : Path
        Chemin de l'image d'origine.
    ligne : int
        Index de ligne du patch dans la grille.
    colonne : int
        Index de colonne du patch dans la grille.
    extension : str
        Extension du fichier de sortie.

    Returns
    -------
    str
        Nom de fichier du patch.
    """
    return f"{image_originale.stem}_patch_L{ligne:03d}_C{colonne:03d}{extension}"


def formater_taille(taille_octets: int) -> str:
    """
    Formate une taille en octets en une chaîne lisible.

    Parameters
    ----------
    taille_octets : int
        Taille en octets.

    Returns
    -------
    str
        Chaîne formatée (ex: '1.23 Mo').
    """
    if taille_octets < 1024:
        return f"{taille_octets} o"
    elif taille_octets < 1024 ** 2:
        return f"{taille_octets / 1024:.1f} Ko"
    elif taille_octets < 1024 ** 3:
        return f"{taille_octets / 1024**2:.2f} Mo"
    else:
        return f"{taille_octets / 1024**3:.2f} Go"
