# ADR 0004 — Comparer les 3 scalers en boucle plutôt que via un `Pipeline` unique

- **Date :** 2026-05-19
- **Statut :** Accepté
- **Périmètre :** Les deux notebooks (`Classification` et `Régression`)

## Contexte

Le sujet impose de tester chaque modèle **sans scaler** et **avec les trois scalers** (`StandardScaler`, `MinMaxScaler`, `RobustScaler`). Deux approches sont possibles :

1. Boucle explicite `(scaler × modèle) → métriques` qui remplit un `DataFrame` récapitulatif.
2. `Pipeline` scikit-learn + `GridSearchCV` sur le paramètre `scaler` (en utilisant `passthrough` pour le cas sans scaler).

## Décision

Adopter l'approche par **boucle explicite** dans la phase de comparaison initiale. Le `GridSearchCV` n'est utilisé qu'en aval, pour optimiser les hyperparamètres du meilleur modèle déjà identifié.

## Alternatives envisagées

1. **Pipeline + GridSearchCV** dès le départ — plus élégant techniquement, mais l'output (`cv_results_`) est moins lisible pour un rendu pédagogique. Les heatmaps modèle × scaler demanderaient un post-traitement supplémentaire.
2. **Une cellule par combinaison** — impraticable (4 scalers × 6-7 modèles = 24-28 cellules).

## Conséquences

- **Positives** :
  - Le code reste lisible et la boucle pédagogique : l'élève voit chaque combinaison.
  - Le `DataFrame` récapitulatif est trivialement convertible en heatmap.
  - Justification systématique possible : à chaque ligne du DataFrame on peut commenter pourquoi le scaler change (ou pas) la performance.
- **Négatives** :
  - Pas de validation croisée à cette étape (juste un split train/test). Les métriques peuvent être un peu bruitées.
  - Mitigation : on applique un `random_state=42` partout, et on confirme les conclusions au moment du `GridSearchCV` (qui lui utilise une CV à 5 plis).
