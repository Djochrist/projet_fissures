"""
Point d'entrée principal du pipeline de préparation du dataset.

Pipeline en 3 étapes (orienté pré-annotation 2025) :

    Étape 1 — Nettoyage
        Détecte et écarte les images corrompues, floues, trop petites.
        Résultat : donnees/nettoyees/

    Étape 2 — Prétraitement
        Redimensionnement, CLAHE, sharpening/débruitage optionnels.
        Résultat : donnees/traitees/

    Étape 3 — Statistiques & Visualisation
        Métriques, histogrammes, comparaisons avant/après.
        Résultat : rapports/

Pourquoi ce pipeline s'arrête ici ?
-------------------------------------
L'annotation manuelle vient APRÈS cette étape.
Le split (train/val/test) et le patching ne sont utiles
QUE lorsque les masques d'annotation existent déjà.
Les effectuer maintenant serait prématuré.

Exécution
---------
    uv run python source/principal.py

Personnalisation
----------------
    Modifier source/configuration.py avant d'exécuter.
"""

import logging
import sys
import time
from pathlib import Path

from source.configuration import (
    ConfigurationPipeline,
    DOSSIER_BRUTES,
    DOSSIER_NETTOYEES,
    DOSSIER_TRAITEES,
    DOSSIER_REJETEES,
    RACINE_PROJET,
)
from source.utilitaires import (
    configurer_journalisation,
    creer_dossiers,
    lister_images,
)
from source.nettoyage import nettoyer_images, rapport_nettoyage
from source.pretraitement import pretraiter_dossier
from source.statistiques import (
    collecter_infos_images,
    exporter_csv,
    generer_rapport_global,
    tracer_histogrammes,
    resumer_dataframe,
)
from source.visualisation import visualiser_pipeline_complet


def main() -> int:
    """
    Fonction principale du pipeline.

    Returns
    -------
    int
        0 = succès, 1 = erreur.
    """
    debut = time.time()

    logger = configurer_journalisation("pipeline_principal")
    logger.info("=" * 60)
    logger.info("PIPELINE DE PRÉPARATION DU DATASET DE FISSURES")
    logger.info("Étapes : Nettoyage → Prétraitement → Statistiques")
    logger.info("=" * 60)

    config = ConfigurationPipeline()

    dossier_rapports = RACINE_PROJET / "rapports"
    dossier_stats    = dossier_rapports / "statistiques"
    dossier_visu     = dossier_rapports / "visualisations"

    creer_dossiers([
        DOSSIER_BRUTES,
        DOSSIER_NETTOYEES,
        DOSSIER_TRAITEES,
        DOSSIER_REJETEES,
        dossier_rapports,
        dossier_stats,
        dossier_visu,
    ])

    images_brutes = lister_images(DOSSIER_BRUTES)
    if not images_brutes:
        logger.warning(
            f"Aucune image trouvée dans '{DOSSIER_BRUTES}'.\n"
            "  → Placez vos images (JPG, JPEG, PNG) dans ce dossier.\n"
            "  → Ou générez des images de test : "
            "uv run python tests/generation_images_test.py"
        )
        return 1

    logger.info(f"{len(images_brutes)} image(s) trouvée(s) dans '{DOSSIER_BRUTES.name}/'")
    resultats: dict = {}

    # -----------------------------------------------------------------------
    # ÉTAPE 1 : NETTOYAGE
    # -----------------------------------------------------------------------
    if config.activer_nettoyage:
        logger.info("")
        logger.info("ÉTAPE 1/3 — Nettoyage des données brutes")
        logger.info("-" * 40)

        resultat_nettoyage = nettoyer_images(
            dossier_source=DOSSIER_BRUTES,
            dossier_destination=DOSSIER_NETTOYEES,
            dossier_rejets=DOSSIER_REJETEES,
            config=config.nettoyage,
        )
        logger.info(rapport_nettoyage(resultat_nettoyage))

        resultats["nettoyage"] = {
            "total":    resultat_nettoyage.nombre_total,
            "acceptees": resultat_nettoyage.nombre_acceptees,
            "rejetees": len(resultat_nettoyage.liste_rejetees),
        }

        if resultat_nettoyage.nombre_acceptees == 0:
            logger.error("Aucune image n'a passé le nettoyage. Pipeline interrompu.")
            return 1

        source_pretraitement = DOSSIER_NETTOYEES
    else:
        logger.info("ÉTAPE 1/3 — Nettoyage ignoré (désactivé)")
        source_pretraitement = DOSSIER_BRUTES

    # -----------------------------------------------------------------------
    # ÉTAPE 2 : PRÉTRAITEMENT
    # -----------------------------------------------------------------------
    if config.activer_pretraitement:
        logger.info("")
        logger.info("ÉTAPE 2/3 — Prétraitement des images")
        logger.info("-" * 40)

        images_traitees = pretraiter_dossier(
            dossier_source=source_pretraitement,
            dossier_destination=DOSSIER_TRAITEES,
            config=config.pretraitement,
        )

        if not images_traitees:
            logger.error("Aucune image traitée. Pipeline interrompu.")
            return 1

        resultats["pretraitement"] = {
            "images_traitees": len(images_traitees),
        }
        source_stats = DOSSIER_TRAITEES
    else:
        logger.info("ÉTAPE 2/3 — Prétraitement ignoré (désactivé)")
        source_stats = source_pretraitement

    # -----------------------------------------------------------------------
    # ÉTAPE 3 : STATISTIQUES & VISUALISATION
    # -----------------------------------------------------------------------
    if config.activer_statistiques:
        logger.info("")
        logger.info("ÉTAPE 3/3 — Statistiques du dataset")
        logger.info("-" * 40)

        df = collecter_infos_images(source_stats)

        if not df.empty:
            if config.statistiques.exporter_csv:
                exporter_csv(df, dossier_stats / "dataset_statistiques.csv")

            if config.statistiques.generer_histogrammes:
                tracer_histogrammes(df, dossier_stats)

            resume = resumer_dataframe(df)
            resultats["statistiques"] = resume

            logger.info(f"  Images analysées    : {resume.get('nb_images', '?')}")
            logger.info(f"  Taille moy. (px)    : {resume.get('largeur_moy', '?')} × {resume.get('hauteur_moy', '?')}")
            logger.info(f"  Taille totale       : {resume.get('taille_totale_mo', '?')} Mo")
            logger.info(f"  Luminosité moy.     : {resume.get('luminosite_moy', '?')}")
            logger.info(f"  Contraste moy.      : {resume.get('contraste_moy', '?')}")
            logger.info(f"  Netteté moy. (Lap.) : {resume.get('variance_laplacien_moy', '?')}")

    if config.activer_visualisation:
        logger.info("")
        logger.info("       — Visualisations comparatives")
        logger.info("-" * 40)

        visualiser_pipeline_complet(
            dossier_brut=DOSSIER_BRUTES,
            dossier_traite=DOSSIER_TRAITEES,
            dossier_sortie=dossier_visu,
            nombre_images=config.statistiques.nombre_images_visualisation,
        )

    # -----------------------------------------------------------------------
    # RAPPORT FINAL
    # -----------------------------------------------------------------------
    logger.info("")
    rapport = generer_rapport_global(
        resultats,
        chemin_sortie=dossier_rapports / "rapport_pipeline.txt",
    )
    logger.info(rapport)

    duree = time.time() - debut
    logger.info(f"Pipeline terminé en {duree:.1f} secondes.")
    logger.info("")
    logger.info("Prochaine étape : annotez les images dans 'donnees/traitees/'")
    logger.info("  Outils recommandés : CVAT, LabelMe, Roboflow")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
