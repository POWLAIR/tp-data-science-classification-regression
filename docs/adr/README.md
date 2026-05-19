# Architecture Decision Records

Cette dossier contient les **ADR** (Architecture Decision Records) du projet. Chaque ADR documente une décision technique significative au moment où elle a été prise, avec son contexte et ses alternatives.

## Format

Chaque ADR suit la structure minimale :

1. **Contexte** — ce qui a rendu la décision nécessaire
2. **Décision** — ce qui a été choisi
3. **Alternatives envisagées** — les autres options et pourquoi elles ont été écartées
4. **Conséquences** — les impacts positifs et négatifs acceptés

## Index

| N° | Titre | Statut |
|---|---|---|
| [0001](0001-exclusion-colonnes-categorielles.md) | Exclusion des colonnes catégorielles textuelles | Accepté |
| [0002](0002-suppression-doublons.md) | Suppression des doublons exacts dans Employee.csv | Accepté |
| [0003](0003-split-chronologique-co2.md) | Split chronologique plutôt qu'aléatoire sur la série Co2 | Accepté |
| [0004](0004-trois-scalers-au-lieu-de-pipeline.md) | Comparer les 3 scalers en boucle plutôt que via un `Pipeline` unique | Accepté |

## Pourquoi des ADR ?

Comme rappelé dans le cours TP6 (déploiement / documentation / soutenabilité) :

> Sans ADR, les décisions techniques deviennent des faits accomplis dont personne ne se souvient pourquoi ils ont été pris. La section "alternatives envisagées" est la plus précieuse — elle évite que des équipes futures réinventent les mêmes discussions.

Ici, les ADR documentent des choix de modélisation qui pourraient sembler arbitraires si on lit seulement les notebooks (pourquoi tel split, pourquoi telle suppression, pourquoi pas un Pipeline…).
