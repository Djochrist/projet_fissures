# Architecture du projet (v2)

## Pipeline simplifié — orienté pré-annotation

Ce pipeline s'arrête volontairement avant l'annotation.
Le split et le patching seront effectués **après** que les masques existent.

```
donnees/brutes/
       │
       ▼  nettoyage.py
donnees/nettoyees/    +    donnees/rejetees/
       │
       ▼  pretraitement.py
donnees/traitees/                 ← images à annoter dans CVAT
       │
       ▼  statistiques.py + visualisation.py
rapports/
  ├── statistiques/   ← histogrammes + CSV
  ├── visualisations/ ← comparaisons avant/après
  └── rapport_pipeline.txt
```

## Structure des modules

```
source/
├── configuration.py  ← Paramètres centralisés (valeurs 2025)
├── utilitaires.py    ← Fonctions partagées (I/O, logs, chemins)
├── nettoyage.py      ← Étape 1 : filtrage des images invalides
├── pretraitement.py  ← Étape 2 : CLAHE, resize, sharpening…
├── statistiques.py   ← Étape 3 : métriques, histogrammes, CSV
├── visualisation.py  ← Comparaisons avant/après (matplotlib)
└── principal.py      ← Orchestrateur (appelle les 3 étapes)
```

## Dépendances entre modules

```
configuration.py  ← (aucune dépendance interne)
utilitaires.py    ← configuration.py
nettoyage.py      ← configuration.py, utilitaires.py
pretraitement.py  ← configuration.py, utilitaires.py
statistiques.py   ← utilitaires.py
visualisation.py  ← utilitaires.py
principal.py      ← tous les modules ci-dessus
```

## Principes de conception

1. **Séparation des responsabilités** — chaque module fait une seule chose.
2. **Configuration centralisée** — tous les paramètres dans `configuration.py`.
3. **Immutabilité des données** — les images originales (brutes/) ne sont jamais modifiées.
4. **Non-destructif** — aucune transformation irréversible n'est appliquée.
5. **Traçabilité** — chaque opération est journalisée dans `donnees/journaux/`.

## Pourquoi split et patching sont absents

| Étape | Quand l'appliquer |
|-------|-------------------|
| **Split** train/val/test | Après annotation — pour éviter que des masques de la même image se retrouvent dans train ET test |
| **Patching** (découpage) | Après annotation — le patch doit embarquer son masque correspondant |

Les appliquer sur des images non annotées n'a aucun sens et complique le workflow d'annotation.
