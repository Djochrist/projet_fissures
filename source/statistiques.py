"""
Module de statistiques et rapports du dataset.

Produit des métriques sur les images à chaque étape du pipeline
pour valider la qualité du dataset avant annotation.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from source.utilitaires import charger_image, lister_images, formater_taille

matplotlib.use("Agg")

logger = logging.getLogger("pipeline.statistiques")


def collecter_infos_images(dossier: Path) -> pd.DataFrame:
    """
    Collecte les métadonnées de toutes les images d'un dossier.

    Métriques collectées par image :
    - dimensions (largeur × hauteur)
    - nombre de canaux
    - taille fichier
    - variance du Laplacien (netteté)
    - luminosité moyenne
    - contraste (écart-type niveaux de gris)

    Parameters
    ----------
    dossier : Path
        Dossier à analyser.

    Returns
    -------
    pd.DataFrame
        Une ligne par image, colonnes = métriques.
    """
    images = lister_images(dossier)
    if not images:
        logger.warning(f"Aucune image dans '{dossier}'")
        return pd.DataFrame()

    lignes = []
    for chemin in tqdm(images, desc=f"Analyse {dossier.name}", unit="img"):
        infos = _analyser_image(chemin)
        if infos:
            lignes.append(infos)

    df = pd.DataFrame(lignes)
    logger.info(f"Statistiques collectées : {len(df)} image(s) dans '{dossier.name}'")
    return df


def _analyser_image(chemin: Path) -> Optional[dict]:
    """Extrait les métriques d'une image individuelle."""
    image = charger_image(chemin)
    if image is None:
        return None

    hauteur, largeur = image.shape[:2]
    nb_canaux = image.shape[2] if len(image.shape) == 3 else 1

    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    laplacien = cv2.Laplacian(gris, cv2.CV_64F)
    variance_laplacien = float(laplacien.var())
    luminosite = float(gris.mean())
    contraste = float(gris.std())
    taille_octets = chemin.stat().st_size

    return {
        "fichier":            chemin.name,
        "largeur":            largeur,
        "hauteur":            hauteur,
        "pixels":             largeur * hauteur,
        "ratio":              round(largeur / hauteur, 3),
        "canaux":             nb_canaux,
        "taille_octets":      taille_octets,
        "taille_mo":          round(taille_octets / (1024 * 1024), 3),
        "variance_laplacien": round(variance_laplacien, 2),
        "luminosite":         round(luminosite, 2),
        "contraste":          round(contraste, 2),
    }


def exporter_csv(df: pd.DataFrame, chemin: Path) -> None:
    """
    Exporte un DataFrame vers un fichier CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Données à exporter.
    chemin : Path
        Chemin du fichier CSV de sortie.
    """
    chemin.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(chemin), index=False, encoding="utf-8-sig")
    logger.info(f"CSV exporté : {chemin}")


def tracer_histogrammes(
    df: pd.DataFrame,
    dossier_sortie: Path,
    prefixe: str = "",
) -> None:
    """
    Génère des histogrammes sur les propriétés du dataset.

    Histogrammes produits :
    - largeur, hauteur, taille fichier
    - variance Laplacien (netteté)
    - luminosité moyenne
    - contraste

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame issu de collecter_infos_images().
    dossier_sortie : Path
        Dossier de destination pour les figures PNG.
    prefixe : str
        Préfixe optionnel pour les noms de fichiers.
    """
    if df.empty:
        logger.warning("DataFrame vide — aucun histogramme généré.")
        return

    dossier_sortie.mkdir(parents=True, exist_ok=True)

    colonnes = [
        ("largeur",            "Largeur (px)",             "Distribution des largeurs"),
        ("hauteur",            "Hauteur (px)",             "Distribution des hauteurs"),
        ("taille_mo",          "Taille (Mo)",              "Distribution des tailles de fichiers"),
        ("variance_laplacien", "Variance Laplacien",       "Netteté des images"),
        ("luminosite",         "Luminosité moyenne [0-255]", "Distribution de la luminosité"),
        ("contraste",          "Contraste (écart-type)",   "Distribution du contraste"),
    ]

    for colonne, xlabel, titre in colonnes:
        if colonne not in df.columns:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))
        valeurs = df[colonne].dropna()

        ax.hist(valeurs, bins=20, color="#1565C0", edgecolor="white", alpha=0.88)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Nombre d'images", fontsize=11)
        ax.set_title(titre, fontsize=13, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        mu = valeurs.mean()
        med = valeurs.median()
        ax.axvline(mu,  color="#E53935", linestyle="--", lw=1.5, label=f"Moyenne : {mu:.1f}")
        ax.axvline(med, color="#43A047", linestyle=":",  lw=1.5, label=f"Médiane : {med:.1f}")
        ax.legend(fontsize=10)

        chemin_fig = dossier_sortie / f"{prefixe}hist_{colonne}.png"
        fig.savefig(str(chemin_fig), dpi=110, bbox_inches="tight")
        plt.close(fig)
        logger.debug(f"  Histogramme : {chemin_fig.name}")

    logger.info(f"Histogrammes générés dans '{dossier_sortie}'")


def generer_rapport_global(
    resultats: dict,
    chemin_sortie: Optional[Path] = None,
) -> str:
    """
    Génère un rapport global du pipeline en texte.

    Parameters
    ----------
    resultats : dict
        Résultats des étapes du pipeline.
        Clés attendues : 'nettoyage', 'pretraitement', 'statistiques'.
    chemin_sortie : Path | None
        Si fourni, sauvegarde le rapport dans ce fichier.

    Returns
    -------
    str
        Rapport complet formaté.
    """
    lignes = [
        "=" * 65,
        "RAPPORT GLOBAL — PIPELINE DE PRÉPARATION DU DATASET",
        "=" * 65,
    ]

    if "nettoyage" in resultats:
        r = resultats["nettoyage"]
        lignes += [
            "",
            "1. NETTOYAGE",
            "-" * 40,
            f"   Images analysées    : {r.get('total', '?')}",
            f"   Images acceptées    : {r.get('acceptees', '?')}",
            f"   Images rejetées     : {r.get('rejetees', '?')}",
        ]

    if "pretraitement" in resultats:
        r = resultats["pretraitement"]
        lignes += [
            "",
            "2. PRÉTRAITEMENT",
            "-" * 40,
            f"   Images traitées     : {r.get('images_traitees', '?')}",
        ]

    if "statistiques" in resultats:
        r = resultats["statistiques"]
        lignes += [
            "",
            "3. STATISTIQUES DU DATASET FINAL",
            "-" * 40,
            f"   Nombre d'images     : {r.get('nb_images', '?')}",
            f"   Taille moy. (px)    : {r.get('largeur_moy', '?')} × {r.get('hauteur_moy', '?')}",
            f"   Taille totale       : {r.get('taille_totale_mo', '?')} Mo",
            f"   Luminosité moy.     : {r.get('luminosite_moy', '?')}",
            f"   Contraste moy.      : {r.get('contraste_moy', '?')}",
            f"   Netteté moy. (Lap.) : {r.get('variance_laplacien_moy', '?')}",
        ]

    lignes += [
        "",
        "PROCHAINE ÉTAPE",
        "-" * 40,
        "   Annotez les images dans 'donnees/traitees/' avec :",
        "   → CVAT          https://www.cvat.ai  (recommandé, export COCO natif)",
        "   → LabelMe       pip install labelme",
        "   → Roboflow      https://roboflow.com  (SaaS, gratuit jusqu'à 3 projets)",
        "   Format cible : COCO JSON (compatible Detectron2 / MMDetection)",
        "=" * 65,
    ]

    rapport = "\n".join(lignes)

    if chemin_sortie is not None:
        chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
        chemin_sortie.write_text(rapport, encoding="utf-8")
        logger.info(f"Rapport global sauvegardé : {chemin_sortie}")

    return rapport


def resumer_dataframe(df: pd.DataFrame) -> dict:
    """
    Calcule un résumé statistique d'un DataFrame d'images.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame issu de collecter_infos_images().

    Returns
    -------
    dict
        Statistiques agrégées.
    """
    if df.empty:
        return {}

    return {
        "nb_images":              len(df),
        "largeur_moy":            round(df["largeur"].mean(), 1)            if "largeur"            in df.columns else None,
        "hauteur_moy":            round(df["hauteur"].mean(), 1)            if "hauteur"            in df.columns else None,
        "taille_totale_mo":       round(df["taille_mo"].sum(), 2)           if "taille_mo"          in df.columns else None,
        "luminosite_moy":         round(df["luminosite"].mean(), 2)         if "luminosite"         in df.columns else None,
        "contraste_moy":          round(df["contraste"].mean(), 2)          if "contraste"          in df.columns else None,
        "variance_laplacien_moy": round(df["variance_laplacien"].mean(), 2) if "variance_laplacien" in df.columns else None,
    }
