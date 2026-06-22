# ADR 0003 — Split chronologique plutôt qu'aléatoire sur la série Co2

- **Date :** 2026-05-19
- **Statut :** Accepté
- **Périmètre :** Rendu 1 — Notebook `Régression` (dataset `Co2.csv`)

## Contexte

`Co2.csv` est une **série temporelle** de 33 points (années 1990 à 2022). Sur une série temporelle, la question du découpage train/test est non triviale : le découpage doit-il être aléatoire (comme pour des données i.i.d.) ou chronologique (premières années en train, dernières en test) ?

Une expérimentation menée dans le notebook (cf. section 10) montre qu'un split aléatoire donne un R² ≈ 0.77, alors qu'un split chronologique donne un R² nettement plus bas. Cet écart trahit une **fuite temporelle** : avec le split aléatoire, le modèle voit en entraînement des années postérieures à celles qu'il est censé prédire en test.

## Décision

Utiliser un **split chronologique 80/20** : les 26 premières années (1990–2015) sont en train, les 7 dernières (2016–2022) sont en test. Toutes les évaluations de modèles utilisent ce split.

## Alternatives envisagées

1. **Split aléatoire** (`train_test_split(shuffle=True)`) — produit des métriques optimistes mais non représentatives d'un cas réel de prévision.
2. **TimeSeriesSplit** de scikit-learn — version plus rigoureuse, utilise plusieurs folds chronologiques pour la validation croisée. Pertinent mais surdimensionné pour 33 points.
3. **Walk-forward validation** — entraîner sur 1990-N et tester sur N+1, puis répéter en augmentant N. Standard en finance ; à nouveau lourd pour 33 points.

## Conséquences

- **Positives** :
  - Les performances mesurées reflètent un cas d'usage réaliste (prédire le futur depuis le passé).
  - Le R² plus modeste obtenu en split chronologique est la **vraie** mesure de performance — moins flatteur mais honnête.
- **Négatives** :
  - Le test set ne contient que 7 points, ce qui rend les métriques volatiles. Une seule année très atypique (2020 — Covid) peut peser énormément.
  - L'apprentissage ne voit pas les années très récentes ; le modèle peut sous-réagir aux dynamiques post-2015.

## Lien

Cette décision est visualisée dans la section *"Rendu non exploitable #2"* du notebook de régression, qui montre explicitement la différence de R² entre les deux stratégies.
