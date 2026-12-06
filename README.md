# Prédire le prix des maisons avec une régression linéaire

Projet de data science réalisé en Python dans le cadre de la Licence 3 IA & Big Data (ESGIS). L'objectif est de **prédire le prix médian des maisons** à partir des caractéristiques d'un quartier, et d'**identifier les facteurs qui influencent ce prix**.

**Jeu de données :** [Boston Housing](https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv) (506 quartiers, 13 variables explicatives, cible `MEDV` en milliers de $).

## Résultats (jeu de test, 98 quartiers)

| Modèle | R² | RMSE | MAPE |
|---|---|---|---|
| Régression simple (LSTAT) | 0,55 | 4,8 k$ | 21,8 % |
| Régression multiple (12 variables) | 0,76 | 3,5 k$ | 15,8 % |
| **Modèle amélioré (log + RM²)** | **0,82** | **3,0 k$** | **13,5 %** |
| Ridge / Lasso | 0,82 | 3,0 k$ | 13,5 % |

**Facteurs clés :** la part de population défavorisée (`LSTAT`) fait baisser le prix, et le nombre de pièces (`RM`) le fait monter, d'environ +3,5 k$ par pièce. La distance aux centres d'emploi, la taxe foncière, le nombre d'élèves par enseignant, la pollution et la criminalité font aussi baisser le prix.

![Facteurs clés](figures/11_facteurs_cles.png)

## Démarche

1. **Nettoyage** : retrait des 16 prix plafonnés à 50 k$ (données censurées) et exclusion de la variable `B`, qui est construite à partir de l'origine ethnique de la population.
2. **Statistique descriptive** : moyenne, médiane et mode interpolés, écart-type, coefficient de variation, corrélations.
3. **Régression simple puis multiple** : coefficients calculés à la main avec les équations normales `(XᵀX)⁻¹Xᵀy`, puis comparés à scikit-learn.
4. **Tests statistiques** : test de Fisher, p-values et intervalles de confiance, multicolinéarité (VIF, valeurs propres, conditionnement).
5. **Descente de gradient** programmée à la main, avec un pas η = 1/L.
6. **Évaluation** : R², MSE, RMSE, MAE, MAPE, validation croisée en 5 plis.
7. **Analyse des résidus** : linéarité, normalité (Shapiro-Wilk), homoscédasticité (Breusch-Pagan), indépendance (Durbin-Watson).
8. **Amélioration** par transformation des variables, puis **régularisation** Ridge et Lasso.

## Contenu du dépôt

```
├── Projet10_Prix_Maisons_Regression.ipynb   # Notebook complet (code + résultats + explications)
├── Projet10_Prix_Maisons_Regression.html    # Version lisible dans un navigateur
├── data/BostonHousing.csv                   # Jeu de données
├── figures/                                 # Graphiques exportés
└── requirements.txt                         # Bibliothèques Python
```

## Exécuter le projet

**Google Colab** (le plus simple) : importer le fichier `.ipynb` dans [Colab](https://colab.research.google.com), puis lancer **Exécution → Tout exécuter**. Les données se téléchargent automatiquement.

**En local :**
```bash
pip install -r requirements.txt
jupyter notebook Projet10_Prix_Maisons_Regression.ipynb
```

## Limites

Les données datent de 1978 et portent sur une seule région. Le prix étudié est une médiane par quartier, pas le prix d'une maison individuelle. Le modèle n'est pas fait pour les biens très haut de gamme, puisque les prix supérieurs à 50 k$ ont été retirés.
