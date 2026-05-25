"""
Tests automatiques du pipeline de préparation du dataset.

Pipeline testé :
    1. Nettoyage — filtrage des images invalides
    2. Prétraitement — CLAHE, redimensionnement, sharpening, débruitage
    3. Statistiques — métriques et histogrammes

Exécution
---------
    uv run pytest tests/test_pipeline.py -v
    uv run python tests/test_pipeline.py
"""

import sys
import tempfile
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from source.configuration import ConfigNettoyage, ConfigPretraitement
from source.utilitaires import (
    charger_image,
    sauvegarder_image,
    lister_images,
    nom_patch,
    formater_taille,
)
from source.nettoyage import (
    calculer_variance_laplacien,
    est_corrompue,
    nettoyer_images,
)
from source.pretraitement import (
    redimensionner_image,
    appliquer_clahe,
    appliquer_sharpening,
    appliquer_debruitage,
    pretraiter_image,
    pretraiter_dossier,
)
from source.statistiques import (
    collecter_infos_images,
    resumer_dataframe,
)
from tests.generation_images_test import (
    generer_texture_mur,
    dessiner_fissure_fine,
    generer_image_floue,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def dossier_temp():
    dossier = Path(tempfile.mkdtemp())
    yield dossier
    shutil.rmtree(dossier, ignore_errors=True)


@pytest.fixture
def image_nette():
    return dessiner_fissure_fine(generer_texture_mur(800, 600, 1), 1)


@pytest.fixture
def image_floue():
    return generer_image_floue(400, 300, 99)


@pytest.fixture
def dossier_images_test(dossier_temp):
    for i in range(10):
        img = dessiner_fissure_fine(generer_texture_mur(640, 480, i), i)
        cv2.imwrite(str(dossier_temp / f"image_{i:02d}.png"), img)
    return dossier_temp


# ============================================================
# Tests des utilitaires
# ============================================================

class TestUtilitaires:

    def test_lister_images_vide(self, dossier_temp):
        assert lister_images(dossier_temp) == []

    def test_lister_images_avec_fichiers(self, dossier_temp):
        for nom in ["a.png", "b.jpg", "c.jpeg", "d.txt", "e.bmp"]:
            (dossier_temp / nom).touch()
        images = lister_images(dossier_temp)
        noms = [p.name for p in images]
        assert "a.png" in noms
        assert "b.jpg" in noms
        assert "c.jpeg" in noms
        assert "d.txt" not in noms
        assert "e.bmp" not in noms

    def test_sauvegarder_et_charger_image(self, dossier_temp, image_nette):
        chemin = dossier_temp / "test.png"
        assert sauvegarder_image(image_nette, chemin)
        rechargee = charger_image(chemin)
        assert rechargee is not None
        assert rechargee.shape == image_nette.shape

    def test_charger_image_inexistante(self, dossier_temp):
        assert charger_image(dossier_temp / "inexistante.png") is None

    def test_formater_taille(self):
        assert "o" in formater_taille(512)
        assert "Ko" in formater_taille(2048)
        assert "Mo" in formater_taille(2 * 1024 * 1024)


# ============================================================
# Tests du nettoyage
# ============================================================

class TestNettoyage:

    def test_variance_laplacien_image_nette(self, image_nette):
        variance = calculer_variance_laplacien(image_nette)
        assert variance > 40.0, f"Image nette attendue, variance={variance:.1f}"

    def test_variance_laplacien_image_floue(self, image_floue):
        variance = calculer_variance_laplacien(image_floue)
        assert variance < 40.0, f"Image floue attendue, variance={variance:.1f}"

    def test_image_non_corrompue(self, dossier_temp, image_nette):
        chemin = dossier_temp / "bonne.png"
        cv2.imwrite(str(chemin), image_nette)
        assert not est_corrompue(chemin)

    def test_fichier_invalide_corrompu(self, dossier_temp):
        chemin = dossier_temp / "corrompu.png"
        chemin.write_bytes(b"CECI_N_EST_PAS_UNE_IMAGE_VALIDE_1234567890")
        assert est_corrompue(chemin)

    def test_nettoyage_global(self, dossier_temp, image_nette, image_floue):
        dossier_src = dossier_temp / "brutes"
        dossier_src.mkdir()
        dossier_dest = dossier_temp / "nettoyees"
        dossier_rejets = dossier_temp / "rejetees"

        cv2.imwrite(str(dossier_src / "nette.png"), image_nette)
        cv2.imwrite(str(dossier_src / "floue.png"), image_floue)

        config = ConfigNettoyage(seuil_flou=40.0)
        resultat = nettoyer_images(dossier_src, dossier_dest, dossier_rejets, config)

        assert resultat.nombre_total == 2
        assert resultat.nombre_acceptees >= 1
        assert resultat.nombre_rejetees_flou >= 1

    def test_nettoyage_dossier_vide(self, dossier_temp):
        src = dossier_temp / "vide"
        src.mkdir()
        config = ConfigNettoyage()
        resultat = nettoyer_images(src, dossier_temp / "d", dossier_temp / "r", config)
        assert resultat.nombre_total == 0
        assert resultat.nombre_acceptees == 0

    def test_seuil_flou_configurable(self, dossier_temp, image_nette):
        """Un seuil très élevé doit rejeter même une image correcte."""
        src = dossier_temp / "src"
        src.mkdir()
        cv2.imwrite(str(src / "img.png"), image_nette)
        config = ConfigNettoyage(seuil_flou=100_000.0)
        r = nettoyer_images(src, dossier_temp / "d", dossier_temp / "r", config)
        assert r.nombre_rejetees_flou == 1


# ============================================================
# Tests du prétraitement
# ============================================================

class TestPretraitement:

    def test_redimensionner_avec_ratio(self, image_nette):
        redim = redimensionner_image(image_nette, (512, 512), conserver_ratio=True)
        assert redim.shape[0] == 512
        assert redim.shape[1] == 512

    def test_redimensionner_sans_ratio(self, image_nette):
        redim = redimensionner_image(image_nette, (300, 200), conserver_ratio=False)
        assert redim.shape == (200, 300, 3)

    def test_redimensionner_petite_image_agrandie(self):
        petite = generer_texture_mur(200, 150, 0)
        redim = redimensionner_image(petite, (800, 600), conserver_ratio=True)
        assert redim.shape[0] == 600
        assert redim.shape[1] == 800

    def test_clahe_meme_taille(self, image_nette):
        resultat = appliquer_clahe(image_nette, clip_limit=2.0, taille_grille=(8, 8))
        assert resultat.shape == image_nette.shape
        assert resultat.dtype == image_nette.dtype

    def test_clahe_ameliore_contraste(self, image_nette):
        """CLAHE doit modifier les valeurs de pixels."""
        resultat = appliquer_clahe(image_nette, clip_limit=2.0)
        assert not np.array_equal(resultat, image_nette)

    def test_clahe_sur_image_gris(self):
        gris = cv2.cvtColor(generer_texture_mur(400, 300, 0), cv2.COLOR_BGR2GRAY)
        resultat = appliquer_clahe(gris, clip_limit=2.0)
        assert resultat.shape == gris.shape
        assert len(resultat.shape) == 2

    def test_clahe_espace_lab_preserve_couleurs(self, image_nette):
        """L'application via LAB ne doit pas créer de décalage colorimétrique excessif."""
        resultat = appliquer_clahe(image_nette, clip_limit=2.0)
        diff_b = abs(int(image_nette[:, :, 0].mean()) - int(resultat[:, :, 0].mean()))
        diff_r = abs(int(image_nette[:, :, 2].mean()) - int(resultat[:, :, 2].mean()))
        assert diff_b < 20, f"Décalage canal B trop élevé : {diff_b}"
        assert diff_r < 20, f"Décalage canal R trop élevé : {diff_r}"

    def test_sharpening_plage_valeurs(self, image_nette):
        nette = appliquer_sharpening(image_nette, force=0.3)
        assert nette.shape == image_nette.shape
        assert nette.min() >= 0
        assert nette.max() <= 255

    def test_sharpening_modifie_image(self, image_nette):
        nette = appliquer_sharpening(image_nette, force=0.3)
        assert not np.array_equal(nette, image_nette)

    def test_debruitage_preserve_taille(self, image_nette):
        debruitee = appliquer_debruitage(image_nette, d=7, sigmaColor=25, sigmaSpace=25)
        assert debruitee.shape == image_nette.shape

    def test_debruitage_reduit_bruit(self):
        """Le filtre bilatéral doit réduire la variance dans les zones homogènes."""
        zone_uniforme = np.full((200, 200, 3), 128, dtype=np.uint8)
        bruit = np.random.default_rng(0).integers(-30, 30, (200, 200, 3), dtype=np.int16)
        image_bruitee = np.clip(zone_uniforme.astype(np.int16) + bruit, 0, 255).astype(np.uint8)
        debruitee = appliquer_debruitage(image_bruitee, d=7, sigmaColor=25, sigmaSpace=25)
        assert debruitee.std() < image_bruitee.std()

    def test_pretraitement_complet_taille(self, image_nette):
        config = ConfigPretraitement(
            taille_cible=(512, 512),
            appliquer_clahe=True,
            appliquer_sharpening=False,
            appliquer_debruitage=False,
        )
        resultat = pretraiter_image(image_nette, config)
        assert resultat.shape[0] == 512
        assert resultat.shape[1] == 512

    def test_pretraitement_gris(self, image_nette):
        config = ConfigPretraitement(convertir_gris=True, taille_cible=None)
        resultat = pretraiter_image(image_nette, config)
        assert len(resultat.shape) == 2, "Sortie gris attendue"

    def test_pretraitement_sans_redimensionnement(self, image_nette):
        config = ConfigPretraitement(taille_cible=None, appliquer_clahe=False)
        resultat = pretraiter_image(image_nette, config)
        assert resultat.shape == image_nette.shape

    def test_pretraitement_dossier(self, dossier_images_test, dossier_temp):
        dossier_dest = dossier_temp / "traitees"
        config = ConfigPretraitement(taille_cible=(512, 512))
        images = pretraiter_dossier(dossier_images_test, dossier_dest, config)
        assert len(images) == 10
        assert all(p.exists() for p in images)

    def test_pretraitement_dossier_format_sortie(self, dossier_images_test, dossier_temp):
        dossier_dest = dossier_temp / "traitees_jpg"
        config = ConfigPretraitement(taille_cible=None, format_sortie="jpg", qualite_jpg=95)
        images = pretraiter_dossier(dossier_images_test, dossier_dest, config)
        assert all(p.suffix == ".jpg" for p in images)


# ============================================================
# Tests des statistiques
# ============================================================

class TestStatistiques:

    def test_collecter_infos_images(self, dossier_images_test):
        df = collecter_infos_images(dossier_images_test)
        assert len(df) == 10
        colonnes = {"largeur", "hauteur", "variance_laplacien", "luminosite", "contraste"}
        assert colonnes.issubset(set(df.columns))

    def test_metriques_coherentes(self, dossier_images_test):
        df = collecter_infos_images(dossier_images_test)
        assert (df["largeur"] > 0).all()
        assert (df["hauteur"] > 0).all()
        assert (df["luminosite"] >= 0).all()
        assert (df["luminosite"] <= 255).all()
        assert (df["variance_laplacien"] >= 0).all()

    def test_resumer_dataframe(self, dossier_images_test):
        df = collecter_infos_images(dossier_images_test)
        resume = resumer_dataframe(df)
        assert resume["nb_images"] == 10
        assert "largeur_moy" in resume
        assert "luminosite_moy" in resume

    def test_dossier_vide(self, dossier_temp):
        df = collecter_infos_images(dossier_temp)
        assert df.empty


# ============================================================
# Point d'entrée direct
# ============================================================

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
