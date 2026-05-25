"""
Pipeline de préparation de dataset d'images de fissures.

Pipeline simplifié en 3 étapes (orienté pré-annotation 2025) :

    1. nettoyage     — Détection et suppression des images invalides
    2. pretraitement — Redimensionnement, CLAHE, sharpening, débruitage
    3. statistiques  — Rapports, histogrammes, comparaisons visuelles

Modules
-------
configuration  : Paramètres centralisés du pipeline (valeurs 2025)
utilitaires    : Fonctions transversales partagées
nettoyage      : Filtrage des images corrompues, floues, trop petites
pretraitement  : Transformations légères et non destructives
visualisation  : Comparaisons avant/après et galeries
statistiques   : Métriques, histogrammes, export CSV
principal      : Orchestrateur du pipeline complet
"""

__version__ = "2.0.0"
__auteur__ = "Pipeline Fissures"
