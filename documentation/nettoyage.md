# Module de nettoyage — Documentation

## Rôle

Le nettoyage est la première étape du pipeline. Son objectif est d'écarter les images qui ne peuvent pas être utilisées utilement pour l'entraînement d'un modèle de segmentation.

## Critères de rejet

### 1. Corruption de fichier
Une image corrompue ne peut pas être chargée. Cela arrive si le fichier a été interrompu lors du téléchargement, si le support de stockage est défaillant, ou si le fichier a été renommé avec une fausse extension.

**Méthode** : Pillow (`Image.verify()`) effectue une vérification plus complète qu'OpenCV et détecte les en-têtes malformés.

### 2. Flou excessif (variance du Laplacien)

**Principe** : L'opérateur Laplacien amplifie les bords et les transitions nettes. Une image nette contient de nombreux bords → variance élevée. Une image floue a des bords atténués → variance faible.

**Seuil recommandé** : 50–100 pour des images de murs.

**Attention** : Les fissures peu contrastées peuvent avoir une faible variance sans être floues. Le seuil doit être ajusté avec prudence. En cas de doute, abaisser le seuil.

### 3. Taille minimale en pixels
Les images trop petites (< 10 000 pixels par défaut) ne contiennent pas assez de détails pour être utiles.

### 4. Taille maximale du fichier
Les fichiers trop volumineux (> 50 Mo par défaut) sont signalés pour éviter les problèmes mémoire lors du traitement.

## Ce qui N'est PAS fait ici

- Pas de seuillage ni de segmentation des fissures.
- Pas de modification des images.
- Pas de jugement sur la présence ou absence de fissures.

## Journalisation

Chaque image acceptée ou rejetée est enregistrée dans `donnees/journaux/` avec la raison du rejet.
