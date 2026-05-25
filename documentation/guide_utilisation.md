# Guide d'utilisation (v2)

## Prérequis

- Python 3.10 ou supérieur
- `uv` : `curl -LsSf https://astral.sh/uv/install.sh | sh`
  ou via pip : `pip install uv`

## Installation

```bash
cd projet_fissures
uv sync
```

## Utilisation

### 1. Placer les images

```
donnees/brutes/
├── mur_01.jpg
├── mur_02.png
└── ...
```

### 2. Lancer le pipeline

```bash
uv run python source/principal.py
```

### 3. Résultats

- `donnees/traitees/` → **images à annoter**
- `donnees/rejetees/` → images écartées avec raison
- `rapports/statistiques/` → histogrammes + CSV
- `rapports/visualisations/` → comparaisons avant/après

## Personnaliser les paramètres

Ouvrir `source/configuration.py` :

```python
# Désactiver CLAHE (images déjà bien contrastées)
config.pretraitement.appliquer_clahe = False

# Augmenter le clip CLAHE (images très sombres)
config.pretraitement.clip_limit_clahe = 2.5

# Ne pas redimensionner (images déjà à bonne taille)
config.pretraitement.taille_cible = None

# Activer le débruitage (images avec bruit capteur)
config.pretraitement.appliquer_debruitage = True

# Seuil flou plus strict (ne garder que les images très nettes)
config.nettoyage.seuil_flou = 80.0
```

## Tests

```bash
# Générer des images synthétiques
uv run python tests/generation_images_test.py

# Vérification complète du pipeline
uv run python tests/verification_pipeline.py

# Tests unitaires
uv run pytest tests/test_pipeline.py -v
```

## Sans uv (pip)

```bash
pip install -r requirements.txt
python source/principal.py
```

## Prochaines étapes

1. Annoter les images dans `donnees/traitees/` avec CVAT ou LabelMe
2. Exporter les annotations en format COCO JSON
3. Effectuer le split train/val/test **sur les images annotées**
4. Effectuer le patching si nécessaire (grandes images)
5. Entraîner Mask R-CNN avec Detectron2 ou MMDetection

Étape 1 — Nettoyage (nettoyage.py)

Ce que ça fait : Le pipeline parcourt toutes tes images dans donnees/brutes/ et écarte celles qui sont inutilisables.

Trois raisons de rejet :

    Image corrompue — le fichier est illisible ou endommagé. Ça arrive quand un téléchargement a été interrompu.
    Image floue — on calcule la "variance du Laplacien", un score qui mesure la netteté. Plus il est haut, plus l'image est nette. Si ce score est trop bas, l'image est rejetée.
    Image trop petite — moins de 10 000 pixels au total, pas assez de détails.

Résultat : Les bonnes images vont dans donnees/nettoyees/, les mauvaises dans donnees/rejetees/.
Étape 2 — Prétraitement (pretraitement.py)

Ce que ça fait : On améliore chaque image de façon légère et non destructive pour que les fissures soient plus visibles à l'annotation.

Les transformations (toutes configurables) :

    Redimensionnement — on ramène toutes les images à la même taille (défaut : 1024×1024) sans déformer l'image (les bords vides restent noirs).
    CLAHE — amélioration locale du contraste. Rend les fissures peu visibles plus faciles à distinguer, sans saturer les zones claires ou sombres.
    Sharpening (désactivé par défaut) — légère amélioration de la netteté.
    Débruitage (désactivé par défaut) — réduit le bruit capteur tout en préservant les contours des fissures.

Ce qu'on ne fait pas : Pas de seuillage, pas de morphologie, pas d'augmentation — tout ce qui pourrait effacer des fissures fines ou créer des artefacts.

Résultat : Images traitées dans donnees/traitees/.
