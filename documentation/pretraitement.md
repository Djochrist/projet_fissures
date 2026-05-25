# Module de prétraitement — Documentation

## Rôle

Le prétraitement prépare les images nettoyées pour l'annotation et l'entraînement futur. L'objectif est d'améliorer la lisibilité sans dégrader les informations utiles.

Transformations faites

Redimensionnement
Pourquoi : Mask R-CNN fonctionne avec des tailles d'entrée fixes. Standardiser les dimensions évite les surprises lors de l'entraînement.

Méthode : Redimensionnement avec conservation du ratio (letterboxing). On n'étire jamais l'image pour ne pas déformer les fissures.

Interpolation : LANCZOS4 pour la réduction (meilleure qualité), CUBIC pour l'agrandissement.

CLAHE (Contrast Limited Adaptive Histogram Equalization)
Pourquoi : Les fissures peu contrastées sur des murs hétérogènes sont difficiles à distinguer sans amélioration du contraste local.

Contrairement à l'égalisation globale d'histogramme, CLAHE agit par petites régions et limite l'amplification du bruit (paramètre `clip_limit`).

Valeurs recommandées :
- `clip_limit` = 1.5 (léger, non destructeur)
- `taille_grille` = (8, 8) (adaptation assez locale)

Sharpening (netteté)
Pourquoi : Peut aider à distinguer les contours de fissures fines.

Méthode : Unsharp masking — soustraction d'une version floutée de l'image originale.

### Débruitage bilatéral
**Pourquoi** : Réduit le bruit de capteur sans estomper les contours des fissures.

**Avantage sur le Gaussian** : Le filtre bilatéral préserve les contours car il tient compte à la fois de la distance spatiale ET de la différence d'intensité.

**Recommandation** : Désactivé par défaut. Activer si les images sont très bruitées.

## Ce qu'on évite

| Transformation | Raison d'exclusion |
|---------------|-------------------|
| Seuillage (Otsu, adaptatif) | Détruit les niveaux de gris, perd les fissures fines |
| Morphologie (érosion/dilatation) | Modifie la forme des fissures |
| Filtre médian fort | Efface les fissures fines |
| Égalisation globale | Sature les zones uniformes |
| Augmentation | Hors périmètre — fera partie de l'entraînement |
