# Choix techniques — Documentation

## Pourquoi Python ?

Python est le standard de facto pour le machine learning et la vision par ordinateur. Les bibliothèques les plus matures (OpenCV, PyTorch, Detectron2) sont toutes Python-first.

## Pourquoi OpenCV pour le traitement d'images ?

OpenCV est optimisé en C++ avec des bindings Python performants. Pour les opérations de lecture, redimensionnement et filtrage, OpenCV est 2 à 10× plus rapide que PIL/Pillow en batch.

Pillow est utilisé uniquement pour la vérification de corruption (`Image.verify()`), car il effectue une validation plus profonde de la structure interne des fichiers.

## Pourquoi uv pour la gestion des dépendances ?

`uv` est un gestionnaire de paquets Python ultra-rapide (écrit en Rust). Il remplace `pip + venv` avec :
- Installation ~10–100× plus rapide
- Résolution de dépendances déterministe
- Commande unique (`uv sync`) pour reproduire l'environnement

## Pourquoi scikit-learn pour le split ?

`train_test_split` de scikit-learn gère correctement la reproductibilité, le mélange et les proportions. Réimplémenter un split correct (stratifié, reproductible, sans biais) de zéro serait risqué.

## Pourquoi CLAHE plutôt qu'une égalisation globale ?

L'égalisation d'histogramme globale calcule une transformation unique pour toute l'image. Si une image contient à la fois une zone très sombre (ombre) et une zone très claire, l'égalisation globale sature les zones extrêmes.

CLAHE calcule une transformation locale pour chaque petite région (tile), puis les interpole doucement. Le paramètre `clip_limit` empêche l'amplification excessive du bruit dans les zones uniformes.

## Pourquoi le filtre bilatéral plutôt que le filtre médian pour le débruitage ?

| Filtre | Préservation des contours | Vitesse | Adapté aux fissures |
|--------|--------------------------|---------|-------------------|
| Médian | Faible | Rapide | Non (efface les fissures fines) |
| Gaussien | Nulle | Très rapide | Non (floute tout) |
| Bilatéral | Très bonne | Lent | Oui |

## Pourquoi le patching avant le split est-il interdit ?

Si on patche d'abord, des patches du même mur (même image) peuvent se retrouver à la fois en train et en test. Le modèle pourrait mémoriser la texture du mur spécifique et afficher de bonnes métriques sur le test sans avoir appris à généraliser. C'est la définition d'une fuite de données.

## Pourquoi pas d'augmentation dans ce pipeline ?

L'augmentation (rotation, flip, changement de luminosité) est une technique d'entraînement, pas de préparation de données. Elle est appliquée à la volée pendant l'entraînement via des bibliothèques comme Albumentations ou torchvision.transforms. L'intégrer ici créerait une confusion entre données réelles et données synthétiques dans le dataset final.

## Pourquoi conserver le format PNG par défaut ?

PNG est sans perte. Les fissures fines (quelques pixels) peuvent être dégradées par la compression JPEG, surtout aux faibles valeurs de qualité. PNG garantit que chaque pixel de l'image traitée est exactement celui qui sera annoté.
