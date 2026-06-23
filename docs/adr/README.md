# Architecture Decision Records

Ce dossier contient les **ADR** (Architecture Decision Records) du projet. Chaque ADR documente une décision technique significative, avec son contexte et ses alternatives.

Les ADR sont répartis sur **trois rendus indépendants** :

- **Rendu 1** — Classification & régression (`sujet.md`)
- **Rendu 2** — Série temporelle univariée (`ML_EFREI_SERIE_TEMPORELLE.ipynb`)
- **CC2** — Série temporelle météo & segmentation de fraude (`CC2_sujet.md`)

## Format

Chaque ADR suit la structure minimale :

1. **Contexte** — ce qui a rendu la décision nécessaire
2. **Décision** — ce qui a été choisi
3. **Alternatives envisagées** — les autres options et pourquoi elles ont été écartées
4. **Conséquences** — les impacts positifs et négatifs acceptés

## Index — Rendu 1 (Classification & Régression)

| N° | Titre | Statut |
|---|---|---|
| [0001](0001-exclusion-colonnes-categorielles.md) | Exclusion des colonnes catégorielles textuelles | Accepté |
| [0002](0002-suppression-doublons.md) | Suppression des doublons exacts dans Employee.csv | Accepté |
| [0003](0003-split-chronologique-co2.md) | Split chronologique plutôt qu'aléatoire sur la série Co2 | Accepté |
| [0004](0004-trois-scalers-au-lieu-de-pipeline.md) | Comparer les 3 scalers en boucle plutôt que via un `Pipeline` unique | Accepté |

## Index — Rendu 2 (Série temporelle)

| N° | Titre | Statut |
|---|---|---|
| [0005](0005-diff-manuelle-arma-d0.md) | Différenciation manuelle puis ARMA avec d = 0 fixe | Accepté |
| [0006](0006-frequence-ms-statsmodels.md) | Fréquence mensuelle explicite (`MS`) pour statsmodels | Accepté |
| [0007](0007-selection-aic-convergence.md) | Sélection AIC parmi les modèles convergés uniquement | Accepté |

## Index — CC2 (Série temporelle météo & Segmentation)

| N° | Titre | Statut |
|---|---|---|
| [0008](0008-resample-meteo-mensuel.md) | Rééchantillonnage horaire → mensuel de la série météo | Accepté |
| [0009](0009-kmeans-k-optimal-fraude.md) | Sélection du nombre de clusters K-Means par concentration de fraude | Accepté |
| [0010](0010-reduction-logique-volumetrie.md) | Réduction logique de la volumétrie des transactions | Accepté |

## Pourquoi des ADR ?

Comme rappelé dans le cours TP6 (déploiement / documentation / soutenabilité) :

> Sans ADR, les décisions techniques deviennent des faits accomplis dont personne ne se souvient pourquoi ils ont été pris. La section "alternatives envisagées" est la plus précieuse — elle évite que des équipes futures réinventent les mêmes discussions.

Les numéros 0001–0004 concernent exclusivement le **Rendu 1** ; les numéros 0005–0007 concernent exclusivement le **Rendu 2** ; les numéros 0008–0010 concernent exclusivement le **CC2**. La numérotation continue évite les collisions si de nouveaux ADR sont ajoutés plus tard.
