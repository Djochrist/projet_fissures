"""
Vérification automatique du pipeline complet.

Exécute le pipeline sur des images synthétiques dans un dossier temporaire
et vérifie que chaque étape produit les résultats attendus.

Exécution
---------
    uv run python tests/verification_pipeline.py
"""

import sys
import shutil
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import cv2

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from tests.generation_images_test import generer_toutes_images_test
from source.configuration import (
    ConfigNettoyage,
    ConfigPretraitement,
)
from source.utilitaires import lister_images
from source.nettoyage import nettoyer_images
from source.pretraitement import pretraiter_dossier
from source.statistiques import collecter_infos_images, resumer_dataframe


@dataclass
class ResultatVerification:
    nom: str
    reussi: bool
    message: str
    duree_ms: float = 0.0
    details: list[str] = field(default_factory=list)


class VerificateurPipeline:
    """Vérifie le pipeline complet : nettoyage → prétraitement → statistiques."""

    def __init__(self, dossier_travail: Path):
        self.dossier = dossier_travail
        self.dossier_brutes    = dossier_travail / "brutes"
        self.dossier_nettoyees = dossier_travail / "nettoyees"
        self.dossier_traitees  = dossier_travail / "traitees"
        self.dossier_rejetees  = dossier_travail / "rejetees"
        self.resultats: list[ResultatVerification] = []

    def executer_tout(self) -> bool:
        print("\n" + "=" * 65)
        print("VÉRIFICATION AUTOMATIQUE DU PIPELINE (v2 — sans split ni patching)")
        print("=" * 65)

        self._verifier_imports_modules()
        self._verifier_generation_images()
        self._verifier_nettoyage()
        self._verifier_pretraitement()
        self._verifier_statistiques()

        return self._afficher_rapport()

    def _run(self, nom: str, fn) -> ResultatVerification:
        debut = time.time()
        try:
            res = fn()
            res.duree_ms = (time.time() - debut) * 1000
            self.resultats.append(res)
            return res
        except Exception as e:
            res = ResultatVerification(
                nom=nom,
                reussi=False,
                message=f"{type(e).__name__}: {e}",
                duree_ms=(time.time() - debut) * 1000,
                details=[traceback.format_exc()],
            )
            self.resultats.append(res)
            return res

    def _verifier_imports_modules(self):
        def fn():
            modules = [
                "source.configuration",
                "source.utilitaires",
                "source.nettoyage",
                "source.pretraitement",
                "source.visualisation",
                "source.statistiques",
                "source.principal",
            ]
            echecs = []
            for m in modules:
                try:
                    __import__(m)
                except ImportError as e:
                    echecs.append(f"{m}: {e}")
            return ResultatVerification(
                nom="Imports des modules",
                reussi=len(echecs) == 0,
                message="; ".join(echecs) if echecs else f"{len(modules)} modules OK",
            )
        self._run("Imports des modules", fn)

    def _verifier_generation_images(self):
        def fn():
            images = generer_toutes_images_test(self.dossier_brutes, verbose=False)
            floues = [p for p in images if "floue" in p.name]
            nettes = [p for p in images if "floue" not in p.name]
            problemes = []
            if len(images) < 10:
                problemes.append(f"Seulement {len(images)} images (attendu ≥ 10)")
            for p in images:
                if not p.exists():
                    problemes.append(f"Fichier manquant : {p.name}")
                    break
            return ResultatVerification(
                nom="Génération des images de test",
                reussi=len(problemes) == 0,
                message="; ".join(problemes) if problemes else
                    f"{len(images)} images ({len(nettes)} valides + {len(floues)} floues)",
            )
        self._run("Génération des images de test", fn)

    def _verifier_nettoyage(self):
        def fn():
            config = ConfigNettoyage(seuil_flou=40.0)
            r = nettoyer_images(
                self.dossier_brutes,
                self.dossier_nettoyees,
                self.dossier_rejetees,
                config,
            )
            problemes = []
            if r.nombre_acceptees == 0:
                problemes.append("Aucune image acceptée")
            if r.nombre_rejetees_flou == 0:
                problemes.append("Aucune image floue rejetée (attendu ≥ 1)")
            nb_sur_disque = len(lister_images(self.dossier_nettoyees))
            if nb_sur_disque != r.nombre_acceptees:
                problemes.append(
                    f"Incohérence : {r.nombre_acceptees} acceptées "
                    f"mais {nb_sur_disque} fichiers sur disque"
                )
            return ResultatVerification(
                nom="Nettoyage des images",
                reussi=len(problemes) == 0,
                message="; ".join(problemes) if problemes else
                    f"{r.nombre_acceptees}/{r.nombre_total} acceptées "
                    f"({r.nombre_rejetees_flou} floues rejetées)",
                details=[
                    f"Acceptées : {r.nombre_acceptees}",
                    f"Rejetées flou : {r.nombre_rejetees_flou}",
                    f"Rejetées corruption : {r.nombre_rejetees_corruption}",
                ],
            )
        self._run("Nettoyage des images", fn)

    def _verifier_pretraitement(self):
        def fn():
            config = ConfigPretraitement(
                taille_cible=(512, 512),
                appliquer_clahe=True,
                clip_limit_clahe=2.0,
                taille_grille_clahe=(8, 8),
            )
            src = lister_images(self.dossier_nettoyees)
            traitees = pretraiter_dossier(self.dossier_nettoyees, self.dossier_traitees, config)
            problemes = []
            if len(traitees) != len(src):
                problemes.append(f"Attendu {len(src)} traitées, obtenu {len(traitees)}")
            for chemin in traitees[:3]:
                if not chemin.exists():
                    problemes.append(f"Fichier manquant : {chemin.name}")
                    break
                img = cv2.imread(str(chemin))
                if img is None:
                    problemes.append(f"Illisible : {chemin.name}")
                    break
                if img.shape[0] != 512 or img.shape[1] != 512:
                    problemes.append(f"Mauvaise taille : {img.shape}")
                    break
            return ResultatVerification(
                nom="Prétraitement des images",
                reussi=len(problemes) == 0,
                message="; ".join(problemes) if problemes else
                    f"{len(traitees)} images → 512×512 px, CLAHE clip=2.0",
            )
        self._run("Prétraitement des images", fn)

    def _verifier_statistiques(self):
        def fn():
            df = collecter_infos_images(self.dossier_traitees)
            problemes = []
            if df.empty:
                return ResultatVerification(
                    nom="Statistiques",
                    reussi=False,
                    message="DataFrame vide",
                )
            attendues = {"fichier", "largeur", "hauteur", "variance_laplacien",
                         "luminosite", "contraste"}
            manquantes = attendues - set(df.columns)
            if manquantes:
                problemes.append(f"Colonnes manquantes : {manquantes}")
            resume = resumer_dataframe(df)
            if not resume or resume.get("nb_images", 0) == 0:
                problemes.append("Résumé vide")
            return ResultatVerification(
                nom="Statistiques",
                reussi=len(problemes) == 0,
                message="; ".join(problemes) if problemes else
                    f"OK — {len(df)} images, lum. moy. {resume.get('luminosite_moy', '?')}",
            )
        self._run("Statistiques", fn)

    def _afficher_rapport(self) -> bool:
        print("\n" + "=" * 65)
        print("RAPPORT DE VÉRIFICATION")
        print("=" * 65)

        nb_ok = sum(1 for r in self.resultats if r.reussi)
        total = len(self.resultats)

        for r in self.resultats:
            icone = "✓" if r.reussi else "✗"
            statut = "OK" if r.reussi else "ECHEC"
            print(f"  [{icone}] {r.nom:48s} {statut:6s}  ({r.duree_ms:.0f}ms)")
            if not r.reussi:
                print(f"       → {r.message}")
            for d in r.details:
                print(f"         • {d}")

        print("-" * 65)
        print(f"  Résultat : {nb_ok}/{total} vérifications réussies")
        if nb_ok == total:
            print("  SUCCÈS — Pipeline opérationnel.")
        else:
            print("  ATTENTION — Erreurs détectées.")
        print("=" * 65)
        return nb_ok == total


def main() -> int:
    dossier_temp = Path(tempfile.mkdtemp(prefix="verification_"))
    try:
        return 0 if VerificateurPipeline(dossier_temp).executer_tout() else 1
    finally:
        shutil.rmtree(dossier_temp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
