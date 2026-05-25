"""
Générateur d'images de test simulant des murs et des fissures.

Ce module crée synthétiquement plusieurs catégories d'images pour
valider le pipeline sans nécessiter de vraies photographies :

- Murs normaux avec fissures fines
- Murs avec fissures épaisses
- Murs avec textures complexes
- Images floues (pour tester le filtre de flou)
- Images normales sans fissure
- Images avec bruit

Les images générées sont placées dans donnees/brutes/ pour être
traitées par le pipeline principal.
"""

import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from source.configuration import DOSSIER_BRUTES


def generer_texture_mur(
    largeur: int = 800,
    hauteur: int = 600,
    graine: int = 0,
) -> np.ndarray:
    """
    Génère une image de fond simulant la texture d'un mur en béton.

    Parameters
    ----------
    largeur, hauteur : int
        Dimensions de l'image.
    graine : int
        Graine pour reproductibilité.

    Returns
    -------
    np.ndarray
        Image BGR simulant un mur.
    """
    rng = np.random.default_rng(graine)

    base = rng.integers(160, 210, dtype=np.uint8)
    image = np.full((hauteur, largeur, 3), base, dtype=np.uint8)

    bruit = rng.integers(-15, 15, (hauteur, largeur, 3), dtype=np.int16)
    image = np.clip(image.astype(np.int16) + bruit, 0, 255).astype(np.uint8)

    image = cv2.GaussianBlur(image, (3, 3), 0)

    nb_taches = rng.integers(5, 15)
    for _ in range(nb_taches):
        cx = rng.integers(0, largeur)
        cy = rng.integers(0, hauteur)
        rayon = rng.integers(5, 30)
        intensite = int(rng.integers(140, 180))
        couleur = (intensite, intensite, intensite)
        cv2.circle(image, (cx, cy), rayon, couleur, -1)
        image = cv2.GaussianBlur(image, (5, 5), 0)

    return image


def dessiner_fissure_fine(
    image: np.ndarray,
    graine: int = 0,
) -> np.ndarray:
    """
    Dessine une fissure fine sinueuse sur l'image.

    Parameters
    ----------
    image : np.ndarray
        Image de fond (sera modifiée en place via une copie).
    graine : int
        Graine aléatoire.

    Returns
    -------
    np.ndarray
        Image avec fissure ajoutée.
    """
    img = image.copy()
    rng = np.random.default_rng(graine)
    hauteur, largeur = img.shape[:2]

    x = int(rng.integers(largeur // 4, largeur // 2))
    y = 0
    longueur = hauteur
    couleur_fissure = (30, 30, 30)

    for _ in range(longueur):
        if 0 <= x < largeur and 0 <= y < hauteur:
            cv2.circle(img, (x, y), 1, couleur_fissure, -1)
        x += int(rng.integers(-2, 3))
        x = max(0, min(x, largeur - 1))
        y += 1

    return img


def dessiner_fissure_epaisse(
    image: np.ndarray,
    graine: int = 0,
) -> np.ndarray:
    """
    Dessine une fissure épaisse avec branches sur l'image.

    Parameters
    ----------
    image : np.ndarray
        Image de fond.
    graine : int
        Graine aléatoire.

    Returns
    -------
    np.ndarray
        Image avec fissure épaisse.
    """
    img = image.copy()
    rng = np.random.default_rng(graine)
    hauteur, largeur = img.shape[:2]

    x_debut = int(rng.integers(largeur // 4, 3 * largeur // 4))
    y_debut = int(rng.integers(50, hauteur // 4))
    x_fin = x_debut + int(rng.integers(-largeur // 4, largeur // 4))
    y_fin = int(rng.integers(3 * hauteur // 4, hauteur - 50))

    epaisseur = int(rng.integers(3, 8))
    couleur = (20, 20, 20)
    cv2.line(img, (x_debut, y_debut), (x_fin, y_fin), couleur, epaisseur)

    nb_branches = int(rng.integers(2, 5))
    for _ in range(nb_branches):
        t = rng.random()
        bx = int(x_debut + t * (x_fin - x_debut))
        by = int(y_debut + t * (y_fin - y_debut))
        bx2 = bx + int(rng.integers(-100, 100))
        by2 = by + int(rng.integers(-80, 80))
        bx2 = max(0, min(bx2, largeur - 1))
        by2 = max(0, min(by2, hauteur - 1))
        cv2.line(img, (bx, by), (bx2, by2), couleur, max(1, epaisseur - 2))

    return img


def dessiner_fissure_peu_contrastee(
    image: np.ndarray,
    graine: int = 0,
) -> np.ndarray:
    """
    Dessine une fissure peu contrastée (difficile à détecter).

    Parameters
    ----------
    image : np.ndarray
        Image de fond.
    graine : int
        Graine aléatoire.

    Returns
    -------
    np.ndarray
        Image avec fissure peu visible.
    """
    img = image.copy()
    rng = np.random.default_rng(graine)
    hauteur, largeur = img.shape[:2]

    x = int(rng.integers(largeur // 3, 2 * largeur // 3))
    y = int(rng.integers(hauteur // 4, hauteur // 2))
    longueur = int(rng.integers(200, 400))
    angle = rng.random() * math.pi

    for i in range(longueur):
        xi = int(x + i * math.cos(angle) + rng.integers(-1, 2))
        yi = int(y + i * math.sin(angle))
        if 0 <= xi < largeur and 0 <= yi < hauteur:
            pixel = img[yi, xi].astype(np.int16)
            assombri = np.clip(pixel - 20, 0, 255).astype(np.uint8)
            img[yi, xi] = assombri

    return img


def generer_image_floue(
    largeur: int = 800,
    hauteur: int = 600,
    graine: int = 0,
) -> np.ndarray:
    """
    Génère une image de mur intentionnellement floue.

    Ces images doivent être détectées et rejetées par le module de nettoyage.

    Parameters
    ----------
    largeur, hauteur : int
        Dimensions de l'image.
    graine : int
        Graine aléatoire.

    Returns
    -------
    np.ndarray
        Image floue.
    """
    image = generer_texture_mur(largeur, hauteur, graine)
    image = cv2.GaussianBlur(image, (51, 51), 20)
    image = cv2.GaussianBlur(image, (31, 31), 15)
    return image


def generer_image_normale(
    largeur: int = 800,
    hauteur: int = 600,
    graine: int = 0,
) -> np.ndarray:
    """
    Génère un mur sans fissure visible.

    Parameters
    ----------
    largeur, hauteur : int
        Dimensions de l'image.
    graine : int
        Graine aléatoire.

    Returns
    -------
    np.ndarray
        Image de mur normal.
    """
    return generer_texture_mur(largeur, hauteur, graine)


def generer_image_avec_bruit(
    largeur: int = 800,
    hauteur: int = 600,
    graine: int = 0,
) -> np.ndarray:
    """
    Génère un mur avec fissure fine et bruit de capteur.

    Parameters
    ----------
    largeur, hauteur : int
        Dimensions de l'image.
    graine : int
        Graine aléatoire.

    Returns
    -------
    np.ndarray
        Image bruitée.
    """
    rng = np.random.default_rng(graine)
    image = generer_texture_mur(largeur, hauteur, graine)
    image = dessiner_fissure_fine(image, graine + 1)
    bruit = rng.integers(-25, 25, image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + bruit, 0, 255).astype(np.uint8)
    return image


def generer_grande_image(
    largeur: int = 2048,
    hauteur: int = 1536,
    graine: int = 0,
) -> np.ndarray:
    """
    Génère une grande image pour tester le patching.

    Parameters
    ----------
    largeur, hauteur : int
        Dimensions (grandes pour déclencher le patching).
    graine : int
        Graine aléatoire.

    Returns
    -------
    np.ndarray
        Grande image de mur.
    """
    image = generer_texture_mur(largeur, hauteur, graine)
    image = dessiner_fissure_epaisse(image, graine)
    image = dessiner_fissure_fine(image, graine + 1)
    return image


def generer_toutes_images_test(
    dossier_sortie: Path,
    verbose: bool = True,
) -> list[Path]:
    """
    Génère l'ensemble des images de test et les sauvegarde dans dossier_sortie.

    Catégories générées :
    - 4 × mur + fissure fine
    - 3 × mur + fissure épaisse
    - 2 × mur + fissure peu contrastée
    - 2 × mur normal
    - 2 × mur bruité
    - 2 × grandes images (pour patching)
    - 3 × images floues (doivent être rejetées par le nettoyage)

    Parameters
    ----------
    dossier_sortie : Path
        Dossier de destination (généralement donnees/brutes/).
    verbose : bool
        Afficher les messages de progression.

    Returns
    -------
    list[Path]
        Liste des chemins des images générées.
    """
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    images_generees: list[Path] = []

    catalogue = [
        # (nom_fichier, fonction_génération, graine, largeur, hauteur, floue)
        ("fissure_fine_01.png", "fine", 10, 800, 600, False),
        ("fissure_fine_02.png", "fine", 20, 900, 700, False),
        ("fissure_fine_03.png", "fine", 30, 750, 550, False),
        ("fissure_fine_04.png", "fine", 40, 850, 650, False),
        ("fissure_epaisse_01.png", "epaisse", 50, 800, 600, False),
        ("fissure_epaisse_02.png", "epaisse", 60, 1000, 800, False),
        ("fissure_epaisse_03.png", "epaisse", 70, 900, 700, False),
        ("fissure_peu_contrastee_01.png", "peu_contrastee", 80, 800, 600, False),
        ("fissure_peu_contrastee_02.png", "peu_contrastee", 90, 900, 650, False),
        ("mur_normal_01.png", "normal", 100, 800, 600, False),
        ("mur_normal_02.png", "normal", 110, 750, 550, False),
        ("mur_avec_bruit_01.png", "bruite", 120, 800, 600, False),
        ("mur_avec_bruit_02.png", "bruite", 130, 850, 650, False),
        ("grande_image_01.png", "grande", 140, 2048, 1536, False),
        ("grande_image_02.png", "grande", 150, 1920, 1440, False),
        ("image_floue_01.png", "floue", 160, 800, 600, True),
        ("image_floue_02.png", "floue", 170, 750, 550, True),
        ("image_floue_03.png", "floue", 180, 900, 700, True),
    ]

    generateurs = {
        "fine": lambda g, w, h: dessiner_fissure_fine(generer_texture_mur(w, h, g), g),
        "epaisse": lambda g, w, h: dessiner_fissure_epaisse(generer_texture_mur(w, h, g), g),
        "peu_contrastee": lambda g, w, h: dessiner_fissure_peu_contrastee(generer_texture_mur(w, h, g), g),
        "normal": lambda g, w, h: generer_image_normale(w, h, g),
        "bruite": lambda g, w, h: generer_image_avec_bruit(w, h, g),
        "grande": lambda g, w, h: generer_grande_image(w, h, g),
        "floue": lambda g, w, h: generer_image_floue(w, h, g),
    }

    for nom, type_image, graine, largeur, hauteur, _ in catalogue:
        generateur = generateurs[type_image]
        image = generateur(graine, largeur, hauteur)
        chemin = dossier_sortie / nom
        cv2.imwrite(str(chemin), image)
        images_generees.append(chemin)
        if verbose:
            print(f"  Générée : {nom} ({largeur}×{hauteur})")

    if verbose:
        print(f"\n{len(images_generees)} image(s) générée(s) dans '{dossier_sortie}'")
        print(f"  Dont {sum(1 for _, t, *_ in catalogue if t == 'floue')} images floues (seront rejetées)")

    return images_generees


if __name__ == "__main__":
    print("Génération des images de test...")
    print("=" * 50)
    images = generer_toutes_images_test(DOSSIER_BRUTES, verbose=True)
    print("=" * 50)
    print("Terminé. Exécutez maintenant le pipeline :")
    print("  uv run python source/principal.py")
