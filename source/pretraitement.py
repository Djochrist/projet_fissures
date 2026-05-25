"""
Module de prétraitement des images.

Ce module applique un ensemble de transformations légères et configurables
sur les images nettoyées pour les préparer à l'annotation manuelle.

Philosophie (2025)
------------------
Les fissures présentent une grande variété d'aspects :
- fines ou épaisses,
- très contrastées ou quasi invisibles,
- sur fond lisse, texturé ou peint.

Règle absolue : ne jamais dégrader ou perdre d'information visuelle.
L'annotateur humain a besoin de voir les fissures clairement.
Tout traitement qui masquerait une fissure ou créerait un artefact
est à proscrire.

Ordre des transformations
--------------------------
1. Conversion gris (optionnel, en premier pour économiser du calcul)
2. Redimensionnement avec letterboxing
3. CLAHE sur canal L (espace LAB) — amélioration contraste locale
4. Sharpening unsharp masking — optionnel, très léger
5. Débruitage bilatéral — optionnel, préserve les contours

Chaque transformation est indépendante et activable/désactivable
individuellement dans ConfigPretraitement.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from source.configuration import ConfigPretraitement
from source.utilitaires import charger_image, lister_images, sauvegarder_image


logger = logging.getLogger("pipeline.pretraitement")


def redimensionner_image(
    image: np.ndarray,
    taille_cible: tuple[int, int],
    conserver_ratio: bool = True,
) -> np.ndarray:
    """
    Redimensionne une image vers une taille cible.

    Avec conserver_ratio=True, utilise le letterboxing :
    l'image est mise à l'échelle pour tenir dans le rectangle cible
    sans déformation, puis centrée sur un fond noir.

    Déformer une image de fissure changerait la géométrie de la fissure
    et perturberait l'annotateur — toujours conserver le ratio.

    Interpolation :
    - Réduction : INTER_LANCZOS4 (meilleure qualité anticrénelage)
    - Agrandissement : INTER_CUBIC (plus doux qu'INTER_LINEAR)

    Parameters
    ----------
    image : np.ndarray
        Image source BGR ou gris.
    taille_cible : tuple[int, int]
        (largeur, hauteur) souhaitées en pixels.
    conserver_ratio : bool
        True = letterboxing sans déformation.

    Returns
    -------
    np.ndarray
        Image redimensionnée, même nombre de canaux que l'entrée.
    """
    largeur_c, hauteur_c = taille_cible
    hauteur_s, largeur_s = image.shape[:2]

    if not conserver_ratio:
        return cv2.resize(image, (largeur_c, hauteur_c), interpolation=cv2.INTER_LANCZOS4)

    facteur = min(largeur_c / largeur_s, hauteur_c / hauteur_s)
    nw = int(largeur_s * facteur)
    nh = int(hauteur_s * facteur)

    interpolation = cv2.INTER_LANCZOS4 if facteur <= 1.0 else cv2.INTER_CUBIC
    image_redim = cv2.resize(image, (nw, nh), interpolation=interpolation)

    if nw == largeur_c and nh == hauteur_c:
        return image_redim

    canaux = image.shape[2] if len(image.shape) == 3 else None
    if canaux:
        canvas = np.zeros((hauteur_c, largeur_c, canaux), dtype=image.dtype)
    else:
        canvas = np.zeros((hauteur_c, largeur_c), dtype=image.dtype)

    dx = (largeur_c - nw) // 2
    dy = (hauteur_c - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = image_redim
    return canvas


def appliquer_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    taille_grille: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Applique CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Pourquoi CLAHE ?
    ----------------
    Les images de murs présentent de fortes variations locales de luminosité
    (zones d'ombre, taches d'humidité, peinture écaillée). Une fissure dans
    une zone sombre peut être invisible sans amélioration du contraste.

    CLAHE résout ce problème en calculant une transformation différente
    pour chaque petite région (tile), puis en les interpolant doucement.
    Le paramètre clip_limit empêche l'amplification excessive du bruit
    dans les zones uniformes.

    Implémentation couleur correcte :
    L'application directe de CLAHE sur les 3 canaux BGR modifie les
    couleurs et crée des artefacts. La bonne pratique est de :
    1. Convertir en espace LAB (Luminance + chrominances A/B)
    2. Appliquer CLAHE uniquement sur L (luminance)
    3. Reconvertir en BGR — les couleurs sont préservées

    Paramètres recommandés 2025 (Hassan et al., crack segmentation) :
    - clip_limit = 2.0 : bon équilibre visibilité / bruit
    - taille_grille = (8, 8) : adaptation locale suffisante

    Parameters
    ----------
    image : np.ndarray
        Image BGR ou gris (uint8).
    clip_limit : float
        Seuil de limitation [1.0–3.0]. Au-delà de 3.0 : risque bruit.
    taille_grille : tuple[int, int]
        Taille des tuiles locales.

    Returns
    -------
    np.ndarray
        Image avec contraste local amélioré, même format que l'entrée.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=taille_grille)

    if len(image.shape) == 2:
        return clahe.apply(image)

    image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(image_lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def appliquer_sharpening(image: np.ndarray, force: float = 0.3) -> np.ndarray:
    """
    Applique un filtre de netteté par unsharp masking.

    Principe : image_nette = original + force × (original − flou)
    Cela amplifie les hautes fréquences (contours, détails fins)
    sans modifier les basses fréquences (zones uniformes).

    Conseil : rester entre 0.2 et 0.4. Au-delà de 0.5, des halos
    apparaissent aux bords des fissures et peuvent perturber l'annotateur.

    Parameters
    ----------
    image : np.ndarray
        Image BGR ou gris.
    force : float
        Intensité [0.0 – 1.0].

    Returns
    -------
    np.ndarray
        Image avec netteté améliorée (uint8).
    """
    floutee = cv2.GaussianBlur(image, (0, 0), sigmaX=1.5)
    nette = cv2.addWeighted(image, 1.0 + force, floutee, -force, 0)
    return np.clip(nette, 0, 255).astype(np.uint8)


def appliquer_debruitage(
    image: np.ndarray,
    d: int = 7,
    sigmaColor: int = 25,
    sigmaSpace: int = 25,
) -> np.ndarray:
    """
    Applique un débruitage léger par filtre bilatéral.

    Pourquoi bilatéral et pas gaussien ?
    -------------------------------------
    Le filtre gaussien floute uniformément — il efface aussi bien
    le bruit que les contours des fissures fines.

    Le filtre bilatéral tient compte de deux distances :
    - distance spatiale entre pixels (comme le gaussien)
    - distance d'intensité entre pixels

    Si deux pixels voisins ont des niveaux de gris très différents
    (= un bord, une fissure), le filtre bilatéral n'atténue PAS
    la différence. Les contours sont donc préservés.

    Paramètres 2025 recommandés :
    d=7 (rayon), sigmaColor=25, sigmaSpace=25 — réduction bruit modérée
    sans pertes visuelles sur les fissures fines.

    Parameters
    ----------
    image : np.ndarray
        Image BGR ou gris.
    d : int
        Diamètre du voisinage pour chaque pixel.
    sigmaColor : int
        Écart-type dans l'espace des couleurs.
    sigmaSpace : int
        Écart-type dans l'espace cartésien.

    Returns
    -------
    np.ndarray
        Image débruitée.
    """
    return cv2.bilateralFilter(image, d=d, sigmaColor=sigmaColor, sigmaSpace=sigmaSpace)


def pretraiter_image(image: np.ndarray, config: ConfigPretraitement) -> np.ndarray:
    """
    Applique la chaîne de prétraitement complète à une image.

    Ordre des opérations :
    1. Gris (optionnel) — en premier pour réduire les calculs suivants
    2. Redimensionnement
    3. CLAHE
    4. Sharpening
    5. Débruitage

    Parameters
    ----------
    image : np.ndarray
        Image source BGR, uint8.
    config : ConfigPretraitement
        Paramètres du prétraitement.

    Returns
    -------
    np.ndarray
        Image prétraitée, uint8.
    """
    if config.convertir_gris and len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if config.taille_cible is not None:
        image = redimensionner_image(image, config.taille_cible, config.conserver_ratio)

    if config.appliquer_clahe:
        image = appliquer_clahe(image, config.clip_limit_clahe, config.taille_grille_clahe)

    if config.appliquer_sharpening:
        image = appliquer_sharpening(image, config.force_sharpening)

    if config.appliquer_debruitage:
        p = config.params_debruitage
        image = appliquer_debruitage(
            image,
            d=p.get("d", 7),
            sigmaColor=p.get("sigmaColor", 25),
            sigmaSpace=p.get("sigmaSpace", 25),
        )

    return image


def pretraiter_dossier(
    dossier_source: Path,
    dossier_destination: Path,
    config: ConfigPretraitement,
) -> list[Path]:
    """
    Applique le prétraitement à toutes les images d'un dossier.

    Parameters
    ----------
    dossier_source : Path
        Dossier contenant les images nettoyées.
    dossier_destination : Path
        Dossier de destination pour les images traitées.
    config : ConfigPretraitement
        Paramètres de prétraitement.

    Returns
    -------
    list[Path]
        Liste des chemins des images prétraitées avec succès.
    """
    dossier_destination.mkdir(parents=True, exist_ok=True)
    images = lister_images(dossier_source)
    logger.info(f"Prétraitement de {len(images)} image(s) depuis '{dossier_source.name}'")

    reussies: list[Path] = []

    for chemin in tqdm(images, desc="Prétraitement", unit="img"):
        image = charger_image(chemin)
        if image is None:
            logger.warning(f"  Impossible de charger : {chemin.name}")
            continue

        image_traitee = pretraiter_image(image, config)

        nom_sortie = chemin.stem + f".{config.format_sortie}"
        chemin_sortie = dossier_destination / nom_sortie

        if sauvegarder_image(image_traitee, chemin_sortie, config.qualite_jpg):
            reussies.append(chemin_sortie)
            logger.debug(f"  ✓ {chemin.name} → {nom_sortie}")
        else:
            logger.warning(f"  ✗ Échec sauvegarde : {chemin.name}")

    logger.info(
        f"Prétraitement terminé : {len(reussies)}/{len(images)} images traitées"
    )
    return reussies
