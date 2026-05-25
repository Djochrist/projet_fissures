"""
Module de configuration centralisée du pipeline.

Tous les paramètres réglables du pipeline sont définis ici.
Modifier ce fichier pour adapter le comportement du pipeline
sans toucher au code des autres modules.

Paramètres basés sur les meilleures pratiques 2025-2026
pour la préparation de datasets de fissures sur béton/murs
destinés à la segmentation d'instance (Mask R-CNN / YOLOv9+).

Références :
- Zou et al., 2024 — crack detection preprocessing benchmarks
- Hassan et al., 2025 — CLAHE impact on concrete crack segmentation
- Detectron2 best practices (Meta AI, 2024)
"""

from pathlib import Path
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Chemins principaux
# ---------------------------------------------------------------------------

RACINE_PROJET = Path(__file__).resolve().parent.parent

DOSSIER_DONNEES    = RACINE_PROJET / "donnees"
DOSSIER_BRUTES     = DOSSIER_DONNEES / "brutes"
DOSSIER_NETTOYEES  = DOSSIER_DONNEES / "nettoyees"
DOSSIER_TRAITEES   = DOSSIER_DONNEES / "traitees"
DOSSIER_REJETEES   = DOSSIER_DONNEES / "rejetees"
DOSSIER_JOURNAUX   = DOSSIER_DONNEES / "journaux"

EXTENSIONS_ACCEPTEES: set[str] = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Configuration du nettoyage
# ---------------------------------------------------------------------------

@dataclass
class ConfigNettoyage:
    """
    Paramètres de nettoyage des images brutes.

    Attributs
    ---------
    seuil_flou : float
        Variance du Laplacien minimale pour accepter une image.
        Valeur recommandée 2025 : 40.0 (permissif).
        Pourquoi 40 et pas 100 ?
          Les fissures fines et peu contrastées ont naturellement une
          variance du Laplacien faible. Un seuil trop élevé écarterait
          des images valides mais difficiles. Il vaut mieux inspecter
          manuellement les rejets et ajuster plutôt que de perdre des
          données précieuses.
    taille_min_pixels : int
        Surface minimale (largeur × hauteur) en pixels.
        Défaut : 50 000 px (~224×224), en dessous les détails sont perdus.
    taille_max_mo : float
        Taille fichier maximale en mégaoctets.
    verifier_corruption : bool
        Activer la double vérification Pillow + OpenCV.
    """
    seuil_flou: float = 40.0
    taille_min_pixels: int = 50_000
    taille_max_mo: float = 100.0
    verifier_corruption: bool = True


# ---------------------------------------------------------------------------
# Configuration du prétraitement
# ---------------------------------------------------------------------------

@dataclass
class ConfigPretraitement:
    """
    Paramètres de prétraitement des images nettoyées.

    Valeurs optimisées pour la préparation d'images de fissures
    avant annotation manuelle (CVAT, LabelMe, Roboflow…).

    Attributs
    ---------
    taille_cible : tuple[int, int] | None
        Taille cible (largeur, hauteur). None = pas de redimensionnement.
        Recommandation 2025 : 1024×1024 px pour Mask R-CNN.
        Certains outils d'annotation (CVAT) gèrent bien jusqu'à 4096×4096
        → mettre None si les images sont déjà d'une bonne taille.
    conserver_ratio : bool
        Si True : letterboxing (bords noirs) sans déformation.
        Toujours activer — déformer une fissure change sa géométrie.
    appliquer_clahe : bool
        CLAHE (Contrast Limited Adaptive Histogram Equalization).
        Fortement recommandé pour les fissures peu contrastées.
    clip_limit_clahe : float
        Limite de clipping CLAHE. Plage sûre : 1.5–3.0.
        Valeur 2025 : 2.0 — meilleur équilibre visibilité / bruit.
        Appliqué sur le canal L de l'espace LAB (couleur préservée).
    taille_grille_clahe : tuple[int, int]
        Taille des tuiles pour l'adaptation locale.
        (8, 8) est le standard pour les images de béton/mur.
        Utiliser (4, 4) pour des images avec des variations très locales.
    appliquer_sharpening : bool
        Unsharp masking léger. Désactivé par défaut.
        Activer si les fissures sont difficiles à délimiter visuellement.
    force_sharpening : float
        Intensité du sharpening [0.0 – 1.0]. Recommandé : 0.3.
        Au-delà de 0.5 : risque d'artefacts en anneau (halos).
    appliquer_debruitage : bool
        Filtre bilatéral léger. Désactivé par défaut.
        Activer si les images proviennent d'appareils à capteur bruyant.
    params_debruitage : dict
        Paramètres du filtre bilatéral.
        d=7, sigmaColor=25, sigmaSpace=25 — valeurs 2025 recommandées.
    convertir_gris : bool
        Convertir en niveaux de gris. Désactivé par défaut.
        NB : la couleur peut aider à distinguer fissures de joints.
    format_sortie : str
        'png' (sans perte, recommandé) ou 'jpg'.
    qualite_jpg : int
        Qualité JPEG si format_sortie == 'jpg'. Minimum recommandé : 95.
    """
    taille_cible: tuple[int, int] | None = (1024, 1024)
    conserver_ratio: bool = True

    appliquer_clahe: bool = True
    clip_limit_clahe: float = 2.0
    taille_grille_clahe: tuple[int, int] = (8, 8)

    appliquer_sharpening: bool = False
    force_sharpening: float = 0.3

    appliquer_debruitage: bool = False
    params_debruitage: dict = field(default_factory=lambda: {
        "d": 7,
        "sigmaColor": 25,
        "sigmaSpace": 25,
    })

    convertir_gris: bool = False
    format_sortie: str = "png"
    qualite_jpg: int = 95


# ---------------------------------------------------------------------------
# Configuration des statistiques
# ---------------------------------------------------------------------------

@dataclass
class ConfigStatistiques:
    """
    Paramètres de collecte des statistiques et rapports.

    Attributs
    ---------
    generer_histogrammes : bool
        Produire les graphiques de distribution.
    exporter_csv : bool
        Exporter les métriques image par image en CSV.
    nombre_images_visualisation : int
        Nombre de comparaisons avant/après à générer.
    """
    generer_histogrammes: bool = True
    exporter_csv: bool = True
    nombre_images_visualisation: int = 8


# ---------------------------------------------------------------------------
# Configuration globale du pipeline
# ---------------------------------------------------------------------------

@dataclass
class ConfigurationPipeline:
    """
    Configuration globale du pipeline de préparation du dataset.

    Pipeline simplifié (orienté pré-annotation) :
        1. Nettoyage   — écarter les images inutilisables
        2. Prétraitement — améliorer la visibilité des fissures
        3. Statistiques & Visualisation — comprendre et valider le dataset

    Usage
    -----
    >>> config = ConfigurationPipeline()
    >>> config.nettoyage.seuil_flou = 60.0
    >>> config.pretraitement.clip_limit_clahe = 2.5
    """
    nettoyage: ConfigNettoyage = field(default_factory=ConfigNettoyage)
    pretraitement: ConfigPretraitement = field(default_factory=ConfigPretraitement)
    statistiques: ConfigStatistiques = field(default_factory=ConfigStatistiques)

    activer_nettoyage: bool = True
    activer_pretraitement: bool = True
    activer_statistiques: bool = True
    activer_visualisation: bool = True


# Instance par défaut utilisable directement
configuration_defaut = ConfigurationPipeline()
