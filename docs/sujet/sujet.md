# TP Noté — Data Science

**Année :** 2025/2026
**Formation :** M1 DEV — Bordeaux
**Enseignant :** Arnaud CUEILLE

---

## Barème

### 1. Gestion de la préparation des données *(Numpy, Pandas, Matplotlib)*

| Critère | Points |
|---|---|
| Préparation des données avec argumentation systématique | 2 pts |
| Nettoyage des données avec argumentation systématique | 2 pts |
| Traitement et affichage de l'analyse des données avec argumentation systématique | 2 pts |
| Tableau de bord technique issu du nettoyage, de la préparation et de l'analyse | 2 pts |

### 2. Application des algorithmes de classification et régression

| Critère | Points |
|---|---|
| Classification avec et sans *scalers*, avec argumentation systématique | 6 pts |
| Régression avec et sans *scalers*, avec argumentation systématique | 6 pts |

> **Rappel :** Déterminer le meilleur modèle pour chaque cas, avec argumentation systématique (chaque préparation, chaque graphique, chaque résultat).

---

## Informations importantes et consignes

- Les données sont issues de sites internet de l'état (INSEE, opendata.gouv.fr, Kaggle, …) en accès libre, ou créées de toute pièce pour cet examen.
- Dans tous les cas, **un contrôle des données est impératif**, ainsi que la recherche de la sémantique attachée à chaque variable.

### Rendu

- Les rendus sont à faire via l'application de l'école **« Devoir TEAMS »**.
- Un seul fichier au format **ZIP** contenant un ou plusieurs fichiers **`.ipynb`** doit être rendu, complet avec des cellules texte indiquant le numéro / intitulé de l'exercice.
- Le nom de chaque fichier (Excel, IPYNB, ZIP) doit comporter **NOM et PRÉNOM**, ainsi que la première cellule texte de chaque notebook.

---

## Exercices

### Exercice 1 — Préparation des données *(Numpy, Pandas, Matplotlib)*

#### Dataset `Employee.csv` — Classification

> **Cible :** colonne `LeaveOrNot`
> **Colonnes à exclure :** `Education`, `City`, `Gender`, `EverBenched`

- Effectuer l'analyse statistique descriptive (`describe`).
- Produire un affichage par **boîtes à moustaches**.
- Produire une **matrice de corrélation**.
- Commenter tous les résultats et graphiques via des cellules texte.

#### Dataset `Co2.csv` — Régression

> **Cible :** colonne `co2`
> **Colonnes :** toutes exploitées

- Effectuer l'analyse statistique descriptive des données.
- Produire un affichage par **boîtes à moustaches**.
- Produire une **matrice de corrélation**.
- Commenter tous les résultats et graphiques via des cellules texte.

---

### Exercice 2 — Classification et Régression

#### Classification

- Produire une classification à l'aide de plusieurs modèles vus en cours.
- Déterminer le meilleur modèle manuellement, en testant avec ou sans les outils de changements d'échelle (*scalers* : les trois vus en cours).
- Employer si nécessaire un ou plusieurs graphiques d'aide à l'interprétation ou l'explicabilité des modèles.
- Améliorer les modèles si possible.
- Tester des prédictions cohérentes avec le modèle et le dataset.
- Commenter tous les résultats et les graphiques.

#### Régression

- Produire une régression à l'aide de plusieurs modèles vus en cours.
- Déterminer le meilleur modèle manuellement, en testant avec ou sans les outils de changements d'échelle (*scalers* : les trois vus en cours).
- Employer si nécessaire un ou plusieurs graphiques d'aide à l'interprétation ou l'explicabilité des modèles.
- Améliorer les modèles si possible.
- Tester des prédictions cohérentes avec le modèle et le dataset.
- Commenter tous les résultats et les graphiques.
