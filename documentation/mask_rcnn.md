# Préparation pour Mask R-CNN — Documentation

## Qu'est-ce que Mask R-CNN ?

Mask R-CNN est un modèle de segmentation d'instance : il détecte chaque objet individuellement ET produit un masque binaire précis à la forme de chaque instance.

Pour les fissures, cela signifie que le modèle doit :
1. Détecter chaque fissure comme un objet distinct
2. Produire un masque pixel-à-pixel délimitant précisément la fissure

## Comment ce pipeline prépare Mask R-CNN

### 1. Format des images
Mask R-CNN accepte des images RGB en uint8 [0, 255]. Ce pipeline produit exactement ce format (PNG ou JPEG standardisés).

### 2. Taille des images
Mask R-CNN redimensionne ses entrées en interne (image pyramid). Cependant, des images de 512×1024 px donnent de meilleurs résultats que des images 4K redimensionnées, car les détails fins sont préservés. Le patching produit exactement ce type d'images.

### 3. Structure du dataset
L'entraînement Mask R-CNN (via Detectron2 ou MMDetection) attend typiquement :

```
dataset/
├── train/
│   ├── images/
│   └── annotations/  ← fichiers COCO JSON
├── validation/
│   ├── images/
│   └── annotations/
└── test/
    └── images/
```

Ce pipeline produit la partie `images/`. Les annotations sont l'étape suivante (CVAT, LabelMe, VGG Image Annotator).

### 4. Format d'annotation recommandé (COCO)
Pour Mask R-CNN, le format COCO est le standard. Chaque fissure est annotée avec :
- `bbox` : boîte englobante [x, y, w, h]
- `segmentation` : polygone ou RLE (Run-Length Encoding) du masque

**Outils d'annotation recommandés** :
- CVAT (gratuit, export COCO natif)
- LabelMe (Python, léger)
- Roboflow (SaaS, export COCO)

### 5. Qualité requise pour l'annotation
Les images produites par ce pipeline sont optimisées pour l'annotation :
- Contraste amélioré (CLAHE) → fissures plus visibles
- Résolution préservée → annotation précise des fissures fines
- Taille adaptée → pas de scroll excessif dans l'outil d'annotation

## Prochaines étapes après ce pipeline

1. Annoter les images dans `donnees/patches/train/` avec un outil d'annotation
2. Exporter les annotations au format COCO JSON
3. Répéter pour `validation/`
4. Configurer Detectron2 ou MMDetection avec votre dataset
5. Fine-tuner un modèle Mask R-CNN pré-entraîné sur COCO
6. Évaluer sur `test/` (images non annotées pendant l'entraînement)
