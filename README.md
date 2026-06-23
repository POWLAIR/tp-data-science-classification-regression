# TP Noté — Data Science

> **Auteur :** Paul Claverie  
> **Formation :** M1 DEV — EFREI Bordeaux  
> **Année :** 2025/2026  
> **Enseignant :** Arnaud Cueille

Ce dépôt regroupe **trois rendus indépendants** :

| Rendu | Sujet | Archive Teams | Notebooks |
|---|---|---|---|
| **Rendu 1** | Classification & régression (`docs/sujet/sujet.md`) | [`dist/TP_DS_CLAVERIE_Paul_Rendu1.zip`](dist/TP_DS_CLAVERIE_Paul_Rendu1.zip) | 2 fichiers `.ipynb` |
| **Rendu 2** | Série temporelle univariée (`docs/sujet/ML_EFREI_SERIE_TEMPORELLE.ipynb`) | [`dist/TP_DS_CLAVERIE_Paul_Serie_Temporelle.zip`](dist/TP_DS_CLAVERIE_Paul_Serie_Temporelle.zip) | 1 fichier `.ipynb` |
| **Rendu 3** | Série temporelle météo & segmentation de fraude (`docs/sujet/CC2_sujet.md`) | [`dist/TP_DS_CLAVERIE_Paul_CC2.zip`](dist/TP_DS_CLAVERIE_Paul_CC2.zip) | 2 fichiers `.ipynb` |

> Les trois rendus partagent le même environnement Python (`requirements.txt`) et la documentation des décisions (`docs/adr/`).

---

# Rendu 1 — Classification & Régression

## Aperçu

| Notebook | Dataset | Tâche | Cible | Modèles testés |
|---|---|---|---|---|
| [`notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb`](notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb) | `Employee.csv` (4653 lignes) | Classification binaire | `LeaveOrNot` | 6 modèles × 4 scalers |
| [`notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb`](notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb) | `Co2.csv` (33 lignes) | Régression | `co2` | 7 modèles × 4 scalers |

Chaque notebook contient :

- **Préparation argumentée** : audit qualité, exclusions, nettoyage des doublons, détection d'outliers IQR.
- **Analyse descriptive** : `describe()`, boîtes à moustaches, matrice de corrélation.
- **Tableau de bord technique** après nettoyage.
- **Comparaison** modèle × scaler avec heatmap.
- **Amélioration** par `GridSearchCV` sur le meilleur modèle.
- **Explicabilité** (confusion matrix / ROC / feature importance ; prédit vs réel).
- **Prédictions** sur de nouveaux échantillons cohérents.
- **Exemples non exploitables** commentés (voir ci-dessous).

### ADR applicables

| ADR | Décision |
|---|---|
| [0001](docs/adr/0001-exclusion-colonnes-categorielles.md) | Exclure `Education`, `City`, `Gender`, `EverBenched` |
| [0002](docs/adr/0002-suppression-doublons.md) | Supprimer les doublons exacts d'`Employee.csv` |
| [0003](docs/adr/0003-split-chronologique-co2.md) | Split chronologique sur `Co2.csv` |
| [0004](docs/adr/0004-trois-scalers-au-lieu-de-pipeline.md) | Boucle explicite scaler × modèle |

### Barème (`sujet.md`)

| Critère | Où c'est traité |
|---|---|
| Préparation des données (2 pts) | Notebooks §1-5, ADR 0001 et 0002 |
| Nettoyage des données (2 pts) | Classification §5 ; Régression §4 |
| Analyse + graphiques (2 pts) | Notebooks §6-9 |
| Tableau de bord technique (2 pts) | Classification §10 ; Régression §9 |
| Classification avec/sans scalers (6 pts) | Classification §11-15 |
| Régression avec/sans scalers (6 pts) | Régression §10-15 |

### Pièges documentés

| Notebook | Section | Piège |
|---|---|---|
| Classification | §7 | Boxplot global sans scaling → graphique illisible |
| Régression | §2 | CSV lu sans `decimal=","` → `co2` en `object` |
| Régression | §10 | Split aléatoire sur série temporelle → fuite temporelle |
| Régression | §13 | Polynôme degré 10 sur 33 points → overfitting |

### Exécution

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

jupyter nbconvert --to notebook --execute --inplace \
  notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb \
  notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb
```

Colab : importer un des deux notebooks, uploader `Employee.csv` ou `Co2.csv`.

### Archive Teams

```bash
python3 -c "
import zipfile
files = [
    'notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb',
    'notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb',
]
with zipfile.ZipFile('dist/TP_DS_CLAVERIE_Paul_Rendu1.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, arcname=f.rsplit('/', 1)[-1])
"
```

---

# Rendu 2 — Série temporelle univariée

## Aperçu

| Notebook | Dataset | Tâche | Variable | Modèles |
|---|---|---|---|---|
| [`notebooks/TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb`](notebooks/TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb) | `airline-passengers.csv` (144 mois) | Série temporelle | `Passengers` | Grille ARMA(p,0,q), p,q ∈ {0…4} |

Couverture du cours et du TP final :

- Décomposition additive / multiplicative.
- Autocorrélation (pandas + ACF statsmodels).
- Stationnarité (ADF + différenciation d'ordre 1).
- Détection de la saisonnalité (lags 12, 24, 36).
- Préparation de la série (audit, stratégies documentées).
- Modèles AR / MA / ARMA (série simulée + série réelle).
- **TP** : grille 5×5, tableau AIC, sélection automatique du meilleur modèle convergé.
- Prévisions à 12 mois.
- Exemple non exploitable : ARMA sur série brute non stationnaire (§12).

### ADR applicables

| ADR | Décision |
|---|---|
| [0005](docs/adr/0005-diff-manuelle-arma-d0.md) | Différenciation manuelle puis ARMA avec d = 0 fixe |
| [0006](docs/adr/0006-frequence-ms-statsmodels.md) | Fréquence `MS` explicite via `ensure_monthly_freq()` |
| [0007](docs/adr/0007-selection-aic-convergence.md) | Meilleur modèle = AIC minimal parmi les convergés |

### Exigences (`ML_EFREI_SERIE_TEMPORELLE.ipynb`)

| Exigence | Section notebook |
|---|---|
| Décomposition additive / multiplicative | §3 |
| Autocorrélation | §4 |
| Stationnarité (ADF + différenciation) | §5 |
| Saisonnalité | §6 |
| Préparation de la série | §8 |
| Modèles AR, MA, ARMA | §9 |
| Tableau de bord technique | §10 |
| Grille AR/MA, AIC, meilleur modèle auto | §11 |
| Prévisions | §11 |

### Exécution

```bash
python3 scripts/build_serie_temporelle_nb.py   # optionnel : regénérer le .ipynb

jupyter nbconvert --to notebook --execute --inplace \
  notebooks/TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb
```

Colab : importer le notebook, uploader `airline-passengers.csv`.

### Archive Teams

```bash
python3 -c "
import zipfile
with zipfile.ZipFile('dist/TP_DS_CLAVERIE_Paul_Serie_Temporelle.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('notebooks/TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb',
            arcname='TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb')
"
```

---

# Rendu 3 — Série temporelle météo & Segmentation de fraude

> Sujet : [`docs/sujet/CC2_sujet.md`](docs/sujet/CC2_sujet.md) (transcription du PDF officiel). Barème : **20 points** (2 × 10).

## Aperçu

| Notebook | Dataset | Tâche | Cible / variable | Méthode |
|---|---|---|---|---|
| [`notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieI_Meteo.ipynb`](notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieI_Meteo.ipynb) | `weatherHistory.csv` (96 453 relevés horaires) | Série temporelle | `Temperature (C)` (4ᵉ colonne) | Grille ARIMA(p,d,q) + SARIMA |
| [`notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieII_Segmentation.ipynb`](notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieII_Segmentation.ipynb) | `transactions_train.csv` (300 113 transactions) | Segmentation | `is_fraud` | K-Means + détection de fraude probable |

## Partie I — Analyse univariée d'une série temporelle [10 pts]

- Audit + nettoyage (fuseaux mixtes → UTC naïf, doublons d'horodatage, continuité des dates).
- Étude de la **corrélation globale** des variables numériques.
- Sélection de la **4ᵉ colonne** (`Temperature (C)`) + **rééchantillonnage mensuel** (`MS`, ADR 0008).
- Décomposition **additive** (saisonnalité annuelle constante, valeurs négatives).
- **Stationnarité** : série **déjà stationnaire** (ADF p ≪ 0,05) → **d = 0** (contraste avec le Rendu 2).
- **ACF / PACF** : cycle 12 mois, part AR d'ordre faible.
- **Grille ARIMA(p, d, q)** automatisée (5 × 2 × 5 = 50 modèles) → meilleur par AIC : **ARIMA(2,0,2)**.
- **Prévision 24 mois** : ARIMA (mean-reverting) vs **SARIMA (1,1,1)[12]** (capte le cycle annuel, AIC nettement inférieur).
- Exemple non exploitable : décomposition **multiplicative** sur série à valeurs négatives.

## Partie II — Analyse par segmentation [10 pts]

- Audit + nettoyage (aucun manquant/doublon ; fraude ≈ 1,6 %, classe rare).
- **Réduction logique** : toutes les fraudes + 45 000 légitimes (ADR 0010), encodage one-hot, standardisation.
- **Elbow + Silhouette** (k = 2…9) comme analyse géométrique complémentaire.
- **Critère métier** (ADR 0009) : k qui **maximise les fraudes avérées concentrées** dans un cluster pur → **k = 6** (pureté 98,4 %, rappel 81,6 %).
- Profil du cluster de fraudeurs + visualisation **PCA 2D**.
- **Extraction des fraudes probables** : application au dataset complet → **373 transactions** `is_fraud = 0` au comportement frauduleux à auditer en priorité.

### ADR applicables

| ADR | Décision |
|---|---|
| [0007](docs/adr/0007-selection-aic-convergence.md) | Meilleur modèle = AIC minimal parmi les convergés (grille Partie I) |
| [0008](docs/adr/0008-resample-meteo-mensuel.md) | Rééchantillonnage horaire → mensuel de la série météo |
| [0009](docs/adr/0009-kmeans-k-optimal-fraude.md) | Sélection de k par concentration de fraude (au-delà d'Elbow/silhouette) |
| [0010](docs/adr/0010-reduction-logique-volumetrie.md) | Réduction logique de la volumétrie (toutes les fraudes + échantillon légitime) |

### Exigences (`CC2_sujet.md`)

> Le CC2 est noté **10 + 10 points** (Partie I série temporelle, Partie II segmentation). Le barème générique « classification / régression » du PDF d'en-tête ne s'applique pas à ce sujet.

**Partie I — Série temporelle (10 pts)**

| Exigence sujet | Section notebook |
|---|---|
| Chargement + sémantique des variables | §2 |
| Audit statistique descriptif | §3 |
| Nettoyage (manquants, doublons, continuité des dates, indexation) | §4 |
| Corrélation globale (variables numériques) | §5 |
| Préparation de la 4ᵉ colonne (`Temperature (C)`) | §6 |
| Tendance, saisonnalité, bruit résiduel (décomposition) | §7 |
| Stationnarité (ADF + différenciation) | §8 |
| Autocorrélation globale (ACF) et partielle (PACF) | §9 |
| Tableau de bord technique | §10 |
| Grille `order(p, d, q)` + sélection AIC | §11 |
| Prédiction / projection | §12 |
| Conclusion prévisionnelle | §14 |

**Partie II — Segmentation (10 pts)**

| Exigence sujet | Section notebook |
|---|---|
| Chargement + sémantique des variables | §2 |
| Audit statistique descriptif | §3 |
| Nettoyage et contrôles | §4 |
| Préparation des features (sélection, encodage, scaling) | §5 |
| Analyse descriptive + corrélation avec `is_fraud` | §6 |
| K-Means sur plusieurs k (Elbow + Silhouette) | §7 |
| Sélection du k maximisant les fraudes avérées concentrées | §8 |
| Profil du cluster de fraudeurs | §9 |
| Extraction des fraudes probables non étiquetées | §10 |
| Tableau de bord technique | §11 |
| Conclusion générale | §12 |

### Pièges documentés

| Notebook | Section | Piège |
|---|---|---|
| Partie I Météo | §13 | Décomposition **multiplicative** sur série à températures négatives → composantes incohérentes |

### Exécution

```bash
python3 scripts/build_cc2_partie1_nb.py   # optionnel : regénérer le .ipynb Partie I
python3 scripts/build_cc2_partie2_nb.py   # optionnel : regénérer le .ipynb Partie II

jupyter nbconvert --to notebook --execute --inplace \
  notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieI_Meteo.ipynb \
  notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieII_Segmentation.ipynb
```

Colab : importer un notebook, uploader `weatherHistory.csv` ou `transactions_train.csv`.

### Archive Teams

```bash
python3 -c "
import zipfile
files = [
    'notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieI_Meteo.ipynb',
    'notebooks/TP_DS_CLAVERIE_Paul_CC2_PartieII_Segmentation.ipynb',
]
with zipfile.ZipFile('dist/TP_DS_CLAVERIE_Paul_CC2.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, arcname=f.rsplit('/', 1)[-1])
"
```

---

# Structure du projet (commune)

```
dataSience/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── Employee.csv
│   ├── Co2.csv
│   ├── airline-passengers.csv
│   ├── weatherHistory.csv            # CC2 Partie I
│   ├── transactions_train.csv        # CC2 Partie II
│   └── transactions_test.csv         # CC2 Partie II
├── notebooks/
│   ├── TP_DS_CLAVERIE_Paul_Classification.ipynb
│   ├── TP_DS_CLAVERIE_Paul_Regression.ipynb
│   ├── TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb
│   ├── TP_DS_CLAVERIE_Paul_CC2_PartieI_Meteo.ipynb          # CC2 Partie I
│   └── TP_DS_CLAVERIE_Paul_CC2_PartieII_Segmentation.ipynb  # CC2 Partie II
├── scripts/
│   ├── build_serie_temporelle_nb.py
│   ├── build_cc2_partie1_nb.py                              # CC2 Partie I
│   └── build_cc2_partie2_nb.py                              # CC2 Partie II
├── docs/
│   ├── sujet/
│   │   ├── sujet.md
│   │   ├── ML_EFREI_SERIE_TEMPORELLE.ipynb
│   │   ├── CC2_sujet.md                                     # CC2 (transcription PDF)
│   │   └── EFREI M1 CC2 ... (sujet).pdf
│   └── adr/
│       ├── README.md
│       ├── 0001-exclusion-colonnes-categorielles.md
│       ├── 0002-suppression-doublons.md
│       ├── 0003-split-chronologique-co2.md
│       ├── 0004-trois-scalers-au-lieu-de-pipeline.md
│       ├── 0005-diff-manuelle-arma-d0.md
│       ├── 0006-frequence-ms-statsmodels.md
│       ├── 0007-selection-aic-convergence.md
│       ├── 0008-resample-meteo-mensuel.md                   # CC2
│       ├── 0009-kmeans-k-optimal-fraude.md                  # CC2
│       └── 0010-reduction-logique-volumetrie.md             # CC2
└── dist/
    ├── TP_DS_CLAVERIE_Paul_Rendu1.zip
    ├── TP_DS_CLAVERIE_Paul_Serie_Temporelle.zip
    └── TP_DS_CLAVERIE_Paul_CC2.zip                          # CC2
```

---

# Reproductibilité

- `np.random.seed(42)` + `random_state=42`.
- Validé avec `scikit-learn` 1.9, `pandas` 3.0, `numpy` 2.5, `statsmodels` 0.14.6.
- Décisions documentées dans [`docs/adr/README.md`](docs/adr/README.md) (ADR 0001–0010).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

# Ressources

| Rendu | Librairie / dataset |
|---|---|
| Rendu 1 | [scikit-learn](https://scikit-learn.org/stable/user_guide.html) |
| Rendu 2 & CC2 Partie I | [statsmodels — TSA](https://www.statsmodels.org/stable/tsa.html) |
| CC2 Partie II | [scikit-learn — KMeans](https://scikit-learn.org/stable/modules/clustering.html#k-means) |
| Commun | [pandas](https://pandas.pydata.org/docs/user_guide/) / [seaborn](https://seaborn.pydata.org/) |

| Dataset | Source |
|---|---|
| Airline Passengers | [jbrownlee/Datasets](https://github.com/jbrownlee/Datasets/blob/master/airline-passengers.csv) |
| Weather History | Kaggle — relevés horaires Szeged (2006–2016) |
| digital_fraud_payment | Dataset synthétique fourni pour le CC2 (`transactions_*.csv`) |

---

## Licence

[MIT](LICENSE) — Paul Claverie, 2026.
