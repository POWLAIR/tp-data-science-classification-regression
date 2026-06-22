# ADR 0001 — Exclusion des colonnes catégorielles textuelles

- **Date :** 2026-05-19
- **Statut :** Accepté
- **Périmètre :** Rendu 1 — Notebook `Classification` (dataset `Employee.csv`)

## Contexte

Le dataset `Employee.csv` contient 9 colonnes, dont 4 catégorielles textuelles : `Education` (Bachelors / Masters / PHD), `City` (3 valeurs), `Gender` (Male / Female), `EverBenched` (Yes / No). La consigne du sujet de TP impose explicitement d'exclure ces 4 colonnes du périmètre.

## Décision

Supprimer ces 4 colonnes (`df.drop(columns=[...])`) avant toute analyse ou modélisation. Ne pas les encoder.

## Alternatives envisagées

1. **Encoder via `OneHotEncoder`** — donnerait potentiellement plus d'information au modèle, mais viole la consigne du sujet.
2. **Encoder via `LabelEncoder`** — introduit un ordre artificiel sur des variables non ordinales, ce qui est généralement déconseillé en ML.
3. **Encoder uniquement `Education`** (ordinal Bachelors < Masters < PHD) — plus cohérent métier, mais reste hors-consigne.

## Conséquences

- **Positives** : pipeline plus simple, pas d'étape de transformation catégorielle, comparaison entre modèles plus interprétable.
- **Négatives** : perte d'information probable. La colonne `City` notamment pourrait avoir un effet (turnover plus fort dans certaines villes), de même que `EverBenched` qui est un signal direct lié au risque de départ.
- Les performances finales seront probablement bornées par cette restriction. À mentionner explicitement dans la conclusion.
