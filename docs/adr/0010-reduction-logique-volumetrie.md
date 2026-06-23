# ADR 0010 — Réduction logique de la volumétrie des transactions

- **Date :** 2026-06-23
- **Statut :** Accepté
- **Périmètre :** CC2 — Partie II — Notebook `CC2_PartieII_Segmentation` (dataset `transactions_train.csv`)

## Contexte

Le dataset `transactions_train.csv` comporte **300 113 transactions** pour **~1,6 % de fraudes** (4 871 cas). Le sujet autorise explicitement à **réduire « logiquement »** la volumétrie si l'environnement le justifie.

Or la sélection du nombre de clusters (ADR 0009) implique d'ajuster **K-Means pour 8 valeurs de `k`** avec `n_init=10`, plus un **score de silhouette** — opérations dont le coût croît avec le nombre de lignes. Sur 300 000 points, ces itérations sont lentes (et la silhouette en `O(n²)` est inexploitable sans sous-échantillonnage).

Un **échantillon purement aléatoire** poserait un autre problème : avec un taux de fraude de 1,6 %, il ne conserverait que quelques centaines de fraudes, **diluant le signal rare** que l'on cherche précisément à isoler.

## Décision

Construire un **échantillon de travail à signal préservé** :

1. **Conserver l'intégralité des fraudes avérées** (`is_fraud == 1`, soit 4 871 lignes) — le signal rare est intégralement gardé.
2. Ajouter un **échantillon aléatoire de 45 000 transactions légitimes** (`random_state=42`).
3. Mélanger l'ensemble (~49 871 lignes, taux de fraude ≈ 9,8 %).

Le **clustering et la sélection de `k`** se font sur cet échantillon. Le **modèle final est ensuite appliqué au dataset complet** (300 113 transactions) via `predict`, afin que l'extraction des fraudes probables porte sur **toutes** les transactions.

## Alternatives envisagées

1. **Clustering sur les 300 000 lignes** — fidèle mais coûteux (surtout la silhouette) ; gain de qualité marginal. Écarté pour la phase d'exploration, mais le **scoring final** s'applique bien à tout le dataset.
2. **Échantillon stratifié proportionnel** (conserve 1,6 % de fraude) — représentatif, mais ne garde que ~800 fraudes : signal trop faible pour faire émerger un cluster pur. Écarté.
3. **Sur-échantillonnage synthétique (SMOTE)** — crée des points artificiels, inadapté à une analyse exploratoire de comportements **réels**. Écarté.

## Conséquences

- **Positives** :
  - **Tout le signal de fraude** est exploité pour la formation des clusters → cluster frauduleux net (pureté 98,4 %).
  - Itérations K-Means/silhouette **rapides** ; calculs reproductibles (`seed=42`).
  - L'**extraction finale** (373 fraudes probables) porte sur le **dataset complet**, pas seulement l'échantillon.
- **Négatives** :
  - Le **taux de fraude de l'échantillon (~9,8 %)** ne reflète pas le taux réel (~1,6 %) : les **puretés mesurées sur l'échantillon** sont donc supérieures à la réalité opérationnelle (à interpréter comme un indicateur relatif, confirmé ensuite sur le dataset complet à 91,4 %).
  - Léger biais de représentation des transactions légitimes (atténué par l'application finale au dataset complet).

## Lien

Décision visualisée dans la section 5 du notebook `TP_DS_CLAVERIE_Paul_CC2_PartieII_Segmentation.ipynb`.
