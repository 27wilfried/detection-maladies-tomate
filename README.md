# Détection de maladies de la tomate

Petit réseau de neurones convolutif (CNN) qui classe une photo de feuille de tomate en 3 catégories. C'est mon premier modèle de vision construit de bout en bout, dans un but d'apprentissage.

| Classe | Signification |
|---|---|
| Healthy | feuille saine |
| Early_Blight | alternariose |
| Late_Blight | mildiou |

## Résultat

**93,3 % de bonnes réponses sur le jeu de test** (252 photos sur 270), jamais utilisé pour entraîner ou choisir le modèle. Validation : 93,7 %.

Sur la validation, l'erreur la plus fréquente est de confondre le mildiou avec l'alternariose (10 photos sur 90).

## Données

[PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) : 600 photos par classe, soit 1 260 pour l'entraînement, 270 pour la validation et 270 pour le test.

## Modèle

- Images en 128 x 128, pixels ramenés entre 0 et 1
- Augmentation pendant l'entraînement : retournement, rotation, zoom
- 3 blocs Conv2D + MaxPooling (16, 32, 64 filtres), Dense 64, Dropout 0,3, sortie softmax
- 826 659 paramètres
- EarlyStopping : on garde la version avec la meilleure note de validation

## Limites

- Les photos d'entraînement montrent une seule feuille sur un fond uni. Le modèle n'a pas été évalué sur des photos prises au champ.
- Testé sur une feuille d'apparence saine, d'une autre forme et sur fond blanc, il a répondu Late_Blight à 99,7 %. Un score élevé ne garantit donc pas une bonne réponse.
- Il choisit toujours une des 3 classes, même si la photo n'est pas une feuille de tomate.

## Lancer le projet

Ouvrir Projet_IA_Maladies_Plantes.ipynb dans Google Colab, activer un GPU, puis exécuter les cellules. Le début du notebook contient des exercices sur les images (pixels, redimensionnement, augmentation).

## Outils

Python, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib
