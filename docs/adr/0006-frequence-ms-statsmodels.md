# ADR 0006 — Fréquence mensuelle explicite (`MS`) pour statsmodels

- **Date :** 2026-06-22
- **Statut :** Accepté
- **Périmètre :** Rendu 2 — Notebook `Série temporelle` (chargement + modélisation ARMA)

## Contexte

Après lecture du CSV `airline-passengers.csv` et conversion de la colonne `Month` en index `DatetimeIndex`, pandas n'attache pas automatiquement d'attribut `freq`. Lors des appels à `seasonal_decompose`, `ARIMA` ou `forecast`, statsmodels émet alors un `ValueWarning` :

> *No frequency information was provided, so inferred frequency MS will be used.*

Ces avertissements polluent les sorties du notebook et masquent d'éventuels vrais problèmes. La différenciation (`diff()`) peut par ailleurs faire perdre l'attribut `freq` sur la série résultante.

## Décision

Introduire une constante `MONTHLY_FREQ = "MS"` et une fonction utilitaire `ensure_monthly_freq(series)` qui :

1. Supprime les valeurs manquantes (`dropna()`).
2. Réassigne un `DatetimeIndex` avec `freq="MS"` (Month Start).

Cette fonction est appelée au chargement (`.asfreq(MONTHLY_FREQ)`), avant la grille ARMA et avant tout ajustement `ARIMA` final.

## Alternatives envisagées

1. **Ignorer les warnings** (`warnings.filterwarnings("ignore")` seul) — masque le symptôme sans corriger la cause.
2. **Passer `dates=` et `freq=` à chaque appel ARIMA** — verbeux et répétitif sur 25+ combinaisons.
3. **Réindexation quotidienne** — inadaptée : la série est mensuelle, pas journalière.

## Conséquences

- **Positives** :
  - Sorties notebook propres, sans `ValueWarning` répétés.
  - Les prévisions (`forecast`) et les graphiques temporels utilisent un index cohérent.
  - La fonction est réutilisable si le dataset change (autre série mensuelle).
- **Négatives** :
  - `asfreq("MS")` suppose une série **régulière** (un point par mois). Si des mois manquent, des `NaN` seraient introduits (non le cas ici : 144 mois continus).

## Lien

Implémenté dans la cellule d'imports (`ensure_monthly_freq`) et utilisé dans les sections 2 et 11 du notebook `TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb`.
