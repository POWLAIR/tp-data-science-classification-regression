# ADR 0002 — Suppression des doublons exacts dans Employee.csv

- **Date :** 2026-05-19
- **Statut :** Accepté
- **Périmètre :** Rendu 1 — Notebook `Classification`

## Contexte

Le dataset `Employee.csv` contient 4653 lignes. Après l'exclusion des 4 colonnes catégorielles imposée par ADR 0001, le nombre de doublons exacts grimpe à environ **3389 lignes** (soit ~73 % du dataset). Ces doublons ne sont pas des erreurs de saisie : ils correspondent à des employés qui ne se distinguaient que par les colonnes désormais retirées (`Education`, `City`, `Gender`, `EverBenched`).

## Décision

Supprimer tous les doublons exacts avec `df.drop_duplicates()` après l'exclusion des colonnes.

## Alternatives envisagées

1. **Garder les doublons** — chaque doublon serait re-pondéré dans l'entraînement (effet de sur-représentation), et surtout, un même profil pourrait se retrouver à la fois en train et en test → **fuite de données** entre les deux ensembles.
2. **Garder un échantillonnage** des doublons (par exemple 10 % seulement) — solution intermédiaire arbitraire et difficile à justifier.
3. **Restaurer les colonnes pour désambiguïser puis retirer après split** — viole la consigne et complique inutilement le pipeline.

## Conséquences

- **Positives** :
  - Pas de fuite de données entre train et test.
  - Métriques d'évaluation plus honnêtes (le test set contient des profils réellement inconnus du modèle).
- **Négatives** :
  - Taille effective du dataset réduite à ~1264 lignes — toujours largement suffisant pour les modèles utilisés.
  - La distribution des classes peut légèrement changer (ré-vérifiée après dédoublonnage : reste autour de 60/40).
