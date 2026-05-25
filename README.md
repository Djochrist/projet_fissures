# Pipeline de Préparation de Dataset de Fissures

Pipeline automatisé de nettoyage et prétraitement d'images de fissures sur murs,
**orienté pré-annotation** — conçu pour préparer un dataset propre avant annotation
manuelle (CVAT, LabelMe, Roboflow) et future segmentation d'instance avec Mask R-CNN.

> Version 2.0 — Paramètres optimisés d'après les meilleures pratiques 2025
> (Hassan et al. 2025, Detectron2 guidelines, benchmarks crack detection)

---

## Ce que fait ce pipeline

```
donnees/brutes/
       │
       ▼  Étape 1 — Nettoyage
donnees/nettoyees/        ← images valides (non floues, non corrompues)
donnees/rejetees/         ← images écartées + raison
       │
       ▼  Étape 2 — Prétraitement
donnees/traitees/         ← images prêtes pour annotation
       │
       ▼  Étape 3 — Statistiques & Visualisation
rapports/
  ├── statistiques/       ← histogrammes PNG + dataset_statistiques.csv
  ├── visualisations/     ← comparaisons avant/après
  └── rapport_pipeline.txt
```
---

## Structure du projet

```
projet_fissures/
├── donnees/
│   ├── brutes/        ← Placez vos images ici (.jpg, .jpeg, .png)
│   ├── nettoyees/     ← Résultat de l'étape 1
│   ├── traitees/      ← Résultat de l'étape 2 (images à annoter)
│   ├── rejetees/      ← Images invalides (sous-dossier par raison)
│   └── journaux/      ← Logs horodatés de chaque exécution
│
├── documentation/
│   ├── architecture.md
│   ├── nettoyage.md
│   ├── pretraitement.md
│   ├── mask_rcnn.md
│   ├── choix_techniques.md
│   └── guide_utilisation.md
│
├── source/
│   ├── configuration.py  ← Tous les paramètres (valeurs 2025)
│   ├── nettoyage.py      ← Étape 1 : filtrage
│   ├── pretraitement.py  ← Étape 2 : CLAHE, resize, sharpening…
│   ├── statistiques.py   ← Étape 3 : métriques et rapports
│   ├── visualisation.py  ← Comparaisons avant/après
│   ├── utilitaires.py    ← Fonctions partagées
│   └── principal.py      ← Orchestrateur du pipeline
│
├── tests/
│   ├── generation_images_test.py  ← Génère des images synthétiques
│   ├── test_pipeline.py           ← Tests unitaires pytest
│   └── verification_pipeline.py  ← Vérification d'intégration complète
│
├── pyproject.toml   ← Dépendances et configuration uv
├── requirements.txt ← Pour pip install (sans uv)
├── README.md
└── .gitignore
```

---

## Installation

### Avec uv (recommandé)

```bash
# Installer uv
curl -LsSf https://astral.sh/uv/install.sh | sh   # macOS / Linux
# Windows : powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

cd projet_fissures
uv sync
```

### Avec pip (alternatif)

```bash
cd projet_fissures
pip install -r requirements.txt
```

---

## Utilisation

### Étape 0 — Placer les images brutes

```
donnees/brutes/
├── photo_mur_001.jpg
├── photo_mur_002.png
└── ...
```

> **Sans images ?** Générez des images synthétiques de test :
> ```bash
> uv run python tests/generation_images_test.py
> ```

### Étape 1 — Lancer le pipeline

```bash
uv run python source/principal.py
# ou avec pip :
python source/principal.py
```

### Étape 2 — Vérifier les résultats

| Dossier / Fichier | Contenu |
|---|---|
| `donnees/traitees/` | Images prêtes pour annotation |
| `donnees/rejetees/` | Images écartées (sous-dossier par raison) |
| `rapports/rapport_pipeline.txt` | Résumé texte complet |
| `rapports/statistiques/*.csv` | Métriques détaillées par image |
| `rapports/statistiques/hist_*.png` | Histogrammes de distribution |
| `rapports/visualisations/` | Comparaisons avant/après |

---

## Paramètres optimisés 2025

Tous les paramètres sont dans `source/configuration.py`. Valeurs choisies d'après
les benchmarks 2025 pour les images de fissures sur béton/maçonnerie :

| Paramètre | Valeur | Justification |
|---|---|---|
| `seuil_flou` (Laplacien) | **40.0** | Permissif : les fissures fines ont naturellement une faible variance |
| `taille_min_pixels` | **50 000 px** | ≈ 224×224 — minimum utile pour l'annotation |
| `taille_cible` | **1024×1024 px** | Standard Mask R-CNN, bon compromis détail/performance |
| `appliquer_clahe` | **True** | Essentiel pour les fissures peu contrastées |
| `clip_limit_clahe` | **2.0** | Meilleur équilibre visibilité/bruit (Hassan et al. 2025) |
| `taille_grille_clahe` | **(8, 8)** | Adaptation locale standard pour murs |
| `appliquer_sharpening` | **False** | Désactivé : risque d'halos > 0.4 |
| `appliquer_debruitage` | **False** | Désactivé par défaut, activer si capteur bruyant |
| `params_debruitage` | d=7, σ=25 | Filtre bilatéral — préserve les contours |
| `format_sortie` | **png** | Sans perte — critique pour annotation précise |

### Personnaliser les paramètres

```python
# Dans source/configuration.py :
config = ConfigurationPipeline()

# Exemple : images sombres, contraste insuffisant
config.pretraitement.clip_limit_clahe = 2.5

# Exemple : images déjà à bonne taille, pas de resize
config.pretraitement.taille_cible = None

# Exemple : activer le débruitage
config.pretraitement.appliquer_debruitage = True

# Exemple : seuil flou plus strict
config.nettoyage.seuil_flou = 60.0
```

---

## Tests

```bash
# Vérification complète du pipeline
uv run python tests/verification_pipeline.py

# Tests unitaires (38 tests)
uv run pytest tests/test_pipeline.py -v

# Avec couverture de code
uv run pytest tests/test_pipeline.py -v --cov=source
```

---

## Prochaines étapes — Après ce pipeline

### 1. Annoter avec CVAT (recommandé)

```bash
# Installation locale
pip install cvat-cli
# ou utiliser l'instance en ligne : https://app.cvat.ai
```

- Importer les images depuis `donnees/traitees/`
- Créer des polygones pour chaque fissure
- Exporter au format **COCO JSON** (compatible Detectron2)

### 2. Autres outils d'annotation

| Outil | Type | Export COCO | Lien |
|---|---|---|---|
| CVAT | Local/SaaS | Natif | https://www.cvat.ai |
| LabelMe | Local Python | Via script | `pip install labelme` |
| Roboflow | SaaS | Natif | https://roboflow.com |

### 3. Après annotation : split + patching

Une fois les masques générés, les étapes suivantes seront :
1. **Split** train/validation/test (au niveau des images annotées)
2. **Patching** pour les grandes images (taille cible : 512×512 px, overlap 20%)
3. **Entraînement** Mask R-CNN via Detectron2 ou MMDetection

---

## Dépendances

| Bibliothèque | Version | Usage |
|---|---|---|
| opencv-python-headless | ≥ 4.8 | Traitement d'images (sans dépendances graphiques) |
| Pillow | ≥ 10.0 | Vérification corruption fichiers |
| numpy | ≥ 1.24 | Calculs numériques |
| matplotlib | ≥ 3.7 | Visualisations et histogrammes |
| tqdm | ≥ 4.65 | Barres de progression |
| pandas | ≥ 2.0 | Statistiques et export CSV |

---

## Licence

MIT — Libre d'utilisation, de modification et de distribution.
