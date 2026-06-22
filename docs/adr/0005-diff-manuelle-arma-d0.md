# ADR 0005 — Différenciation manuelle puis ARMA avec d = 0 fixe

- **Date :** 2026-06-22
- **Statut :** Accepté
- **Périmètre :** Rendu 2 — Notebook `Série temporelle` (dataset `airline-passengers.csv`)

## Contexte

Le TP impose de tester jusqu'à **5 valeurs** pour les ordres **AR (p)** et **MA (q)**, **sans traiter le nombre de différenciations (d)** dans la grille de recherche. Or la série `Passengers` brute est **non stationnaire** (tendance croissante + variance croissante, test ADF avec p-value > 0,05).

Deux stratégies coexistent en pratique :

1. Intégrer `d` dans la grille `ARIMA(p, d, q)` et laisser statsmodels différencier en interne.
2. Différencier manuellement la série (`data.diff()`), puis ajuster un ARMA avec **d = 0** sur la série transformée.

## Décision

Appliquer une **différenciation d'ordre 1** en amont (`diff1 = Passengers.diff()`), puis lancer la grille ARMA sur `diff1` avec **d = 0 fixe** pour toutes les combinaisons (p, q) ∈ {0,…,4}².

## Alternatives envisagées

1. **Grille incluant d ∈ {0, 1, 2}** — plus complet statistiquement, mais **hors consigne** du TP (« ne pas traiter la valeur du nombre de niveaux de différenciation »).
2. **ARIMA direct sur la série brute** — possible techniquement avec d > 0 dans le modèle, mais mélange différenciation implicite et explicite ; moins lisible pédagogiquement.
3. **Différenciation saisonnière (d=12)** — pertinent pour la saisonnalité annuelle, mais dépasse le périmètre AR/MA pur du TP.

## Conséquences

- **Positives** :
  - Respect strict de la consigne : seuls **p** et **q** varient dans la grille.
  - La stationnarisation est **visible et argumentée** (test ADF avant/après différenciation).
  - Le pipeline reste aligné avec le cours (différencier si non stationnaire, puis modéliser).
- **Négatives** :
  - La série différenciée reste **quasi-stationnaire** (p-value ADF ≈ 0,05) : une saisonnalité résiduelle subsiste.
  - Les prévisions portent sur `diff1` ; la **réintégration** vers les passagers bruts (tendance + saisonnalité) n'est pas traitée dans ce TP.

## Lien

Décision visualisée dans les sections 5 et 11 du notebook `TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb`. L'exemple non exploitable de la section 12 montre pourquoi ajuster un ARMA directement sur la série brute est incorrect.
