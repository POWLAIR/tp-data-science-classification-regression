# TP Noté — Data Science (Classification & Régression)

> **Auteur :** Paul Claverie  
> **Formation :** M1 DEV — EFREI Bordeaux  
> **Année :** 2025/2026  
> **Enseignant :** Arnaud Cueille

Ce projet contient le rendu complet du TP noté de Data Science. Deux notebooks Jupyter (compatibles Google Colab) couvrent l'intégralité du barème : préparation/nettoyage/EDA, puis modélisation par classification et régression, avec et sans scalers, et amélioration par recherche d'hyperparamètres.

---

## 1. Aperçu rapide — comment ça marche ?

| Notebook | Dataset | Tâche | Cible | Modèles testés |
|---|---|---|---|---|
| [`notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb`](notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb) | `Employee.csv` (4653 lignes) | Classification binaire | `LeaveOrNot` | 6 modèles × 4 scalers |
| [`notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb`](notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb) | `Co2.csv` (33 lignes) | Régression | `co2` | 7 modèles × 4 scalers |

Chaque notebook contient :

- Une **préparation argumentée** : audit qualité, exclusions, nettoyage des doublons, détection d'outliers IQR.
- Une **analyse statistique descriptive** : `describe()`, boîtes à moustaches, matrice de corrélation, distributions par classe / dans le temps.
- Un **tableau de bord technique** synthétisant les indicateurs clés du dataset après nettoyage.
- Une **comparaison systématique** modèle × scaler avec heatmap des métriques.
- Une **amélioration par `GridSearchCV`** sur le meilleur modèle.
- Une **section d'explicabilité** (matrice de confusion / ROC / feature importance pour la classification, prédit vs réel pour la régression).
- Des **prédictions sur de nouveaux échantillons** cohérents avec le dataset.
- Quelques **rendus volontairement non exploitables** commentés pour montrer des pièges courants (voir section 5).

---

## 2. Structure du projet

```
dataSience/
├── README.md                ← ce fichier
├── LICENSE                  ← MIT
├── .gitignore
├── requirements.txt         ← dépendances Python pour exécuter les notebooks
│
├── data/
│   ├── Employee.csv         ← classification (sep=',', décimal=.)
│   └── Co2.csv              ← régression (sep=';', décimal=',' — format européen)
│
├── notebooks/
│   ├── TP_DS_CLAVERIE_Paul_Classification.ipynb
│   └── TP_DS_CLAVERIE_Paul_Regression.ipynb
│
├── docs/
│   ├── sujet/
│   │   ├── sujet.md         ← énoncé du TP (markdown)
│   │   └── sujet.pdf        ← énoncé original (PDF)
│   └── adr/                 ← Architecture Decision Records
│       ├── README.md
│       ├── 0001-exclusion-colonnes-categorielles.md
│       ├── 0002-suppression-doublons.md
│       ├── 0003-split-chronologique-co2.md
│       └── 0004-trois-scalers-au-lieu-de-pipeline.md
│
└── dist/
    └── TP_DS_CLAVERIE_Paul.zip   ← archive prête pour Teams (contient les 2 .ipynb)
```

---

## 3. Comment exécuter — runbook

### 3.1. Sur Google Colab (recommandé pour la correction)

1. Ouvrir [https://colab.research.google.com/](https://colab.research.google.com/) → **Fichier → Importer un notebook**.
2. Importer l'un des deux fichiers `.ipynb` depuis `notebooks/`.
3. La première cellule de chargement contient un `try/except` qui détecte Colab et déclenche un upload du CSV correspondant (`Employee.csv` ou `Co2.csv`) via `files.upload()`.
4. Exécuter toutes les cellules (`Exécution → Tout exécuter`).

> **Astuce** : pour aller plus vite, vous pouvez aussi monter Google Drive et y placer les CSV — le `find_csv()` du notebook gère plusieurs chemins.

### 3.2. En local

```bash
git clone git@github.com:Powlair/tp-data-science-classification-regression.git
cd tp-data-science-classification-regression

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter lab notebooks/
```

Les notebooks détectent automatiquement les CSV dans `data/` (le chargement essaie successivement `./`, `data/`, `../data/`, `../`).

### 3.3. Exécution non interactive (CI / validation)

```bash
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb \
  notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb
```

Les deux notebooks ont été validés de cette façon — aucune cellule ne lève d'erreur à l'exécution complète.

---

## 4. Décisions techniques importantes

Les choix structurants sont documentés en ADR dans [`docs/adr/`](docs/adr/) :

| ADR | Décision | Pourquoi |
|---|---|---|
| [0001](docs/adr/0001-exclusion-colonnes-categorielles.md) | Exclure `Education`, `City`, `Gender`, `EverBenched` | Imposé par le sujet ; évite l'encoding catégoriel |
| [0002](docs/adr/0002-suppression-doublons.md) | Supprimer ~3389 doublons exacts d'`Employee.csv` | Évite la fuite de données entre train et test |
| [0003](docs/adr/0003-split-chronologique-co2.md) | Split train/test chronologique sur `Co2.csv` | Évite la fuite temporelle ; simule un cas de prévision réaliste |
| [0004](docs/adr/0004-trois-scalers-au-lieu-de-pipeline.md) | Boucle explicite `(scaler × modèle)` plutôt qu'un `Pipeline` | Lisibilité pédagogique du tableau récapitulatif |

---

## 5. Rendus volontairement non exploitables

Le sujet et la pédagogie veulent que l'on **identifie aussi les pièges**. Les notebooks contiennent trois exemples explicitement marqués comme non exploitables, avec leur explication :

| Notebook | Section | Piège illustré | Pourquoi c'est mauvais |
|---|---|---|---|
| Classification | §7 | Boxplot global de toutes les variables sur un seul axe sans scaling | `JoiningYear` (~2015) écrase visuellement les autres variables (1–7) → graphique illisible |
| Régression | §2 | Lecture du CSV sans `decimal=","` | La colonne `co2` est typée `object` → toute opération arithmétique plante |
| Régression | §10 | Split train/test aléatoire sur série temporelle | R² gonflé artificiellement par fuite temporelle |
| Régression | §13 | Régression polynomiale degré 10 sur 33 points | Overfitting évident, extrapolation aberrante post-2022 |

---

## 6. Critères du barème — couverture

| Critère (sujet) | Où c'est traité |
|---|---|
| Préparation des données avec argumentation systématique (2 pts) | Notebooks §1-5, ADR 0001 et 0002 |
| Nettoyage des données avec argumentation systématique (2 pts) | Notebook Classification §5 ; Notebook Régression §4 |
| Analyse des données + graphiques argumentés (2 pts) | Notebooks §6-9 |
| Tableau de bord technique (2 pts) | Notebooks §10 (Classification) et §9 (Régression) |
| Classification avec/sans scalers + argumentation (6 pts) | Notebook Classification §11-15 |
| Régression avec/sans scalers + argumentation (6 pts) | Notebook Régression §10-15 |

---

## 7. Reproductibilité et soutenabilité

- **Reproductibilité** : `np.random.seed(42)` + `random_state=42` partout. La sortie des notebooks (graphiques, tableaux, métriques) est déterministe sur une même version de scikit-learn.
- **Versions épinglées** : `requirements.txt` fixe des bornes minimales pour les bibliothèques. Les notebooks ont été validés avec `scikit-learn` 1.8, `pandas` 3.0, `numpy` 2.4.
- **Bus factor** : ce projet est un rendu individuel, donc le bus factor est de 1 par construction. La documentation (README + ADR) compense en rendant les décisions reproductibles par n'importe qui.
- **Licences** : code sous MIT (cf. `LICENSE`). Les datasets sont issus du cours et ne sont pas redistribués sous licence spécifique.

---

## 8. Rendu pour Teams

L'archive prête à déposer dans Devoir Teams se trouve dans `dist/TP_DS_CLAVERIE_Paul.zip`. Elle contient uniquement les deux fichiers `.ipynb` conformément à la consigne *« un seul fichier au format ZIP contenant un ou plusieurs fichiers .ipynb »*.

Pour la regénérer après modification :

```bash
python3 -c "
import zipfile
files = ['notebooks/TP_DS_CLAVERIE_Paul_Classification.ipynb',
        'notebooks/TP_DS_CLAVERIE_Paul_Regression.ipynb']
with zipfile.ZipFile('dist/TP_DS_CLAVERIE_Paul.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, arcname=f.rsplit('/', 1)[-1])
"
```

---

## 9. Ressources utilisées

- [scikit-learn — User Guide](https://scikit-learn.org/stable/user_guide.html)
- [pandas — User Guide](https://pandas.pydata.org/docs/user_guide/)
- [seaborn — Statistical data visualization](https://seaborn.pydata.org/)
- Datasets : le sujet précise *« données issues de sites internet de l'état (INSEE, opendata.gouv.fr, Kaggle, …) en accès libre, ou créées de toute pièce pour cet examen »*.

---

## Licence

[MIT](LICENSE) — Paul Claverie, 2026.
