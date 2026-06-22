# TP Noté — Data Science

> **Auteur :** Paul Claverie  
> **Formation :** M1 DEV — EFREI Bordeaux  
> **Année :** 2025/2026  
> **Enseignant :** Arnaud Cueille

Ce dépôt regroupe **deux rendus indépendants** :

| Rendu | Sujet | Archive Teams | Notebooks |
|---|---|---|---|
| **Rendu 1** | Classification & régression (`docs/sujet/sujet.md`) | [`dist/TP_DS_CLAVERIE_Paul_Rendu1.zip`](dist/TP_DS_CLAVERIE_Paul_Rendu1.zip) | 2 fichiers `.ipynb` |
| **Rendu 2** | Série temporelle univariée (`docs/sujet/ML_EFREI_SERIE_TEMPORELLE.ipynb`) | [`dist/TP_DS_CLAVERIE_Paul_Serie_Temporelle.zip`](dist/TP_DS_CLAVERIE_Paul_Serie_Temporelle.zip) | 1 fichier `.ipynb` |

> Les deux rendus partagent le même environnement Python (`requirements.txt`) et la documentation des décisions (`docs/adr/`).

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

# Structure du projet (commune)

```
dataSience/
├── README.md
├── requirements.txt
├── data/
│   ├── Employee.csv              
│   ├── Co2.csv 
│   └── airline-passengers.csv    
├── notebooks/
│   ├── TP_DS_CLAVERIE_Paul_Classification.ipynb   
│   ├── TP_DS_CLAVERIE_Paul_Regression.ipynb       
│   └── TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb 
├── scripts/
│   └── build_serie_temporelle_nb.py               
├── docs/
│   ├── sujet/
│   │   ├── sujet.md                               
│   │   ├── sujet.pdf
│   │   └── ML_EFREI_SERIE_TEMPORELLE.ipynb        
│   └── adr/
│       ├── README.md
│       ├── 0001-exclusion-colonnes-categorielles.md
│       ├── 0002-suppression-doublons.md
│       ├── 0003-split-chronologique-co2.md
│       ├── 0004-trois-scalers-au-lieu-de-pipeline.md
│       ├── 0005-diff-manuelle-arma-d0.md
│       ├── 0006-frequence-ms-statsmodels.md
│       └── 0007-selection-aic-convergence.md
│   └── dist/
│       ├── TP_DS_CLAVERIE_Paul_Rendu1.zip               
│       └── TP_DS_CLAVERIE_Paul_Serie_Temporelle.zip     
```

---

# Reproductibilité

- `np.random.seed(42)` + `random_state=42`.
- Validé avec `scikit-learn` 1.8, `pandas` 3.0, `numpy` 2.4–2.5, `statsmodels` 0.14.
- Décisions documentées dans [`docs/adr/README.md`](docs/adr/README.md).

---

# Ressources

- [scikit-learn](https://scikit-learn.org/stable/user_guide.html) — Rendu 1
- [statsmodels — TSA](https://www.statsmodels.org/stable/tsa.html) — Rendu 2
- [pandas](https://pandas.pydata.org/docs/user_guide/) / [seaborn](https://seaborn.pydata.org/)
- Dataset Airline Passengers : [jbrownlee/Datasets](https://github.com/jbrownlee/Datasets/blob/master/airline-passengers.csv)

---

## Licence

[MIT](LICENSE) — Paul Claverie, 2026.
