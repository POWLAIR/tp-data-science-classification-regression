# ADR 0008 — Rééchantillonnage horaire → mensuel de la série météo

- **Date :** 2026-06-23
- **Statut :** Accepté
- **Périmètre :** CC2 — Partie I — Notebook `CC2_PartieI_Meteo` (dataset `weatherHistory.csv`)

## Contexte

Le fichier **Weather History** contient **~96 453 relevés horaires** (2006–2016) avec des horodatages à **fuseaux mixtes** (±02:00 l'été, ±01:00 l'hiver), 24 doublons d'horodatage et quelques trous ponctuels. Le sujet impose d'étudier la **série univariée de la 4ᵉ colonne** (`Temperature (C)`) et de construire une grille `order(p, d, q)` AR/MA, puis une prédiction.

Travailler directement sur ~96 000 points horaires pose deux problèmes :

1. **Coût de calcul** : une grille ARMA (50 ajustements `ARIMA`) sur 96 000 points est prohibitive et instable.
2. **Lisibilité du signal** : le bruit météo horaire (micro-variations) masque la **saisonnalité annuelle**, qui est l'information pertinente pour une projection « de dimension raisonnable ».

## Décision

Agréger la température en **moyenne mensuelle** via `serie.resample("MS").mean()` après :

1. parsing des horodatages en **UTC** puis conversion en **datetime naïf** (`tz_localize(None)`),
2. tri chronologique et **suppression des doublons d'horodatage**,
3. fixation explicite de la fréquence `index.freq = "MS"`.

On obtient une série propre de **133 points mensuels**, sans valeur manquante, sur laquelle s'appuient la décomposition, les tests ADF/ACF/PACF, la grille ARMA et la prévision.

## Alternatives envisagées

1. **Conserver la granularité horaire** — fidèle aux données brutes, mais calcul ARMA inexploitable et saisonnalité noyée dans le bruit. Écarté.
2. **Rééchantillonnage quotidien (`D`)** — ~4 000 points : compromis intermédiaire, mais la saisonnalité annuelle (période 365) devient difficile à modéliser avec un ARMA d'ordre faible. Écarté.
3. **Rééchantillonnage mensuel (`MS`)** — période saisonnière = 12, série compacte et stable. **Retenu.**

## Conséquences

- **Positives** :
  - Série **stationnaire** dès l'origine (ADF p ≪ 0,05) : le cycle annuel rend la moyenne mean-reverting → la grille retient **d = 0**, ce qui est argumenté et cohérent.
  - Grille ARMA **rapide et stable** ; saisonnalité de période **12** clairement visible (décomposition, ACF aux lags 12/24).
  - Nettoyage des fuseaux/doublons centralisé en amont du rééchantillonnage.
- **Négatives** :
  - Perte de la variabilité intra-mensuelle (acceptable : hors objectif de la projection saisonnière).
  - La moyenne mensuelle lisse les extrêmes (canicules / vagues de froid ponctuelles).

## Lien

Décision visualisée dans les sections 4 et 6 du notebook `TP_DS_CLAVERIE_Paul_CC2_PartieI_Meteo.ipynb`.
