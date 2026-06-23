# ADR 0009 — Sélection du nombre de clusters K-Means par concentration de fraude

- **Date :** 2026-06-23
- **Statut :** Accepté
- **Périmètre :** CC2 — Partie II — Notebook `CC2_PartieII_Segmentation` (dataset `transactions_train.csv`)

## Contexte

Le sujet demande de rechercher des clusters via **K-Means selon plusieurs nombres de clusters**, puis de **sélectionner le nombre de clusters qui confirme le maximum de fraudes avérées** dans un même cluster, afin d'en extraire les fraudes probables.

Les critères géométriques classiques de choix de `k` ne suffisent pas :

- La **méthode du coude (Elbow)** sur ces données comportementales continues ne présente **pas de coude franc** (l'inertie décroît régulièrement).
- Le **score de silhouette** reste **faible** (~0,12) et varie peu avec `k` : il mesure la séparation géométrique, **pas la pertinence métier** (capacité à isoler la fraude).

## Décision

Définir un **critère de sélection orienté métier**, fidèle à l'énoncé :

1. Pour chaque `k` ∈ [2, 9], ajuster un K-Means (`n_init=10`, `random_state=42`).
2. Identifier dans chaque partition le **cluster le plus frauduleux** (taux de `is_fraud` maximal = **pureté**).
3. Retenir le **k qui maximise le nombre de fraudes avérées** concentrées dans ce cluster, **sous contrainte de pureté > 0,5** (pour écarter les gros clusters diffus des petits `k`).

Elbow et silhouette sont **conservés et commentés** (section 7) comme analyse complémentaire, mais ne sont pas le critère décisif.

## Résultat obtenu

- **k retenu = 6** : un cluster **compact** émerge avec une **pureté de 98,4 %** (4 040 transactions dont 3 977 fraudes avérées), soit un **rappel de 81,6 %** des fraudes connues de l'échantillon.
- Les petits `k` (2–5) ne produisent qu'un gros cluster diffus à ~10 % de fraude (inexploitable) ; au-delà de k=6 le nombre de fraudes concentrées diminue.

## Alternatives envisagées

1. **Choix par silhouette maximale** — purement géométrique, ne garantit pas l'isolement de la fraude. Écarté.
2. **Choix par coude (Elbow)** — pas de coude exploitable ici. Écarté.
3. **Maximiser uniquement le nombre brut de fraudes dans un cluster** — sans contrainte de pureté, favorise les gros clusters peu spécifiques. Écarté au profit du critère combiné **concentration × pureté**.

## Conséquences

- **Positives** :
  - Sélection **alignée sur l'objectif** : isoler les comportements frauduleux, pas optimiser une métrique abstraite.
  - Cluster final **très pur** → liste de fraudes probables **fiable et actionnable**.
- **Négatives** :
  - Le critère **utilise `is_fraud`** pour choisir `k` (semi-supervision) : acceptable car la variable est fournie comme vérité partielle, mais le clustering lui-même reste **non supervisé** (`is_fraud` exclu des features).
  - Dépend du `random_state` et de l'échantillon (cf. ADR 0010) ; reproductible avec `seed=42`.

## Lien

Décision visualisée dans les sections 7 à 9 du notebook `TP_DS_CLAVERIE_Paul_CC2_PartieII_Segmentation.ipynb`.
