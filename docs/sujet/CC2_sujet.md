# Data Science — TP Noté (CC2)

> **Année :** 2025/2026
> **Formation :** M1 DEV — Bordeaux
> **Enseignant :** Arnaud Cueille

Transcription structurée du sujet `EFREI M1 CC2 SERIE TEMPORELLE & SEGMENTATION Arnaud CUEILLE (sujet).pdf`.

---

## Les parties du contrôle continu

1. **Exercice de gestion de la préparation des données** avec les librairies NumPy, Pandas et Matplotlib :
   - Préparation des données avec argumentation systématique : **2 points**
   - Nettoyage des données avec argumentation systématique : **2 points**
   - Traitement et affichage de l'analyse des données avec argumentation systématique : **2 points**
   - Tableau de bord technique issu du nettoyage, de la préparation et de l'analyse des données : **2 points**

2. **Exercice simple d'application** avec les algorithmes de classification, régression et segmentation :
   - Classification avec et sans application des « scalers », avec argumentation systématique : **6 points**
   - Régression avec et sans application des « scalers », avec argumentation systématique : **6 points**

> Pour rappel, déterminer le meilleur modèle pour chaque cas, avec argumentation systématique (chaque préparation, chaque graphique, chaque résultat).

---

## Informations importantes et consignes

- Les données sont issues de sites internet de l'état (INSEE, opendata.gouv.fr, Kaggle, …) en accès libre ou créées de toutes pièces pour cet examen.
- Dans tous les cas, un **contrôle des données est impératif**, comme la recherche de la **sémantique attachée à chaque variable**.

### Modalités de rendu

- Les rendus sont à faire via l'application de l'école « Devoir TEAMS ».
- Un seul fichier au format **ZIP** contenant un ou plusieurs fichiers au format **.ipynb** doit être rendu complet, avec des **cellules texte** pour indiquer le numéro / intitulé de l'exercice.
- Le nom de chaque fichier (Excel, IPYNB, ZIP) doit comporter **NOM et PRÉNOM** de l'étudiant, ainsi que la **première cellule texte** de chaque notebook.

---

## PARTIE I : ANALYSE UNIVARIÉE D'UNE SÉRIE TEMPORELLE ET PRÉDICTION — [10 points]

- Charger les données du fichier **« Weather History »** placé dans Teams.
- Analyser globalement le contenu du dataset (analyse statistique descriptive de base, préparation des données éventuellement nécessaires, …).
- Contrôler et nettoyer le dataset (valeurs manquantes, doublons, continuité des dates, indexation, …).
- Préparer les données du dataset en fonction du besoin exprimé plus bas (sélection des variables utiles au projet).
- Analyser les **propriétés importantes** de la série temporelle : tendance, stationnarité, saisonnalité, bruit résiduel selon la situation rencontrée, autocorrélation globale et partielle, …
- Réaliser les graphiques correspondants à toutes les étapes qui le justifient.
- Commenter ces résultats systématiquement, tant sur un plan graphique que numérique lorsque cela se justifie.
- Étudier la **corrélation globale** du dataset (variables numériques) avec des conclusions.
- Étudier la **série univariée qui correspond à la quatrième colonne**.
- Mettre en place une analyse pour déterminer la **meilleure solution parmi les combinaisons possibles AR et MA** en testant à l'aide de `order(p, d, q)`, en produisant chaque test à la main (un par cellule) **ou** bien via une **boucle automatisée**.
- Étudier une **prédiction / projection** d'une dimension raisonnable sur cette même colonne.
- Commenter chacun de ces résultats, tant sur un plan graphique que numérique lorsque cela se justifie.
- Émettre une **conclusion générale** sur la partie prévisionnelle.

---

## PARTIE II : ANALYSE PAR SEGMENTATION — [10 points]

- Charger les données du fichier **« digital_fraud_payment.zip »** (si la volumétrie est trop importante pour votre environnement, il est possible de la réduire « logiquement »).
- Analyser globalement le contenu du dataset (analyse statistique descriptive de base, préparation des données, éventuels nettoyages nécessaires, …).
- Contrôler et nettoyer le dataset si nécessaire (valeurs manquantes, doublons, continuité des dates, …).
- Préparer les données du dataset en fonction du besoin exprimé plus bas (sélection des variables utiles).
- Ce dataset comporte une colonne qui indique la présence d'une transaction qualifiée de **« fraude »**. Cependant, il se peut que d'autres transactions soient aussi des fraudes avérées, mais **non détectées**. Il est par conséquent essentiel de **rechercher des comportements de fraudeurs par similitude** sur l'espace vectoriel fourni. Suivant les clusters constitués, la plus forte correspondance entre le contenu d'un cluster et la variable qui garantit le cas d'une fraude doit permettre de déterminer les **transactions non encore détectées en tant que fraude probable**, dont des experts humains devront contrôler en priorité l'état réel.
- Mettre en place la recherche de clusters via **KMEANS** selon plusieurs nombres de clusters distincts.
- Contrôler que les fraudes sont avérées dans un des clusters constitués et **sélectionner le nombre de clusters qui confirme le maximum de fraudes avérées dans ce cluster**, puis en extraire les transactions non encore identifiées en tant que fraude mais qui représentent possiblement des transactions fraudées.
- Réaliser les graphiques correspondants à toutes les étapes qui le justifient.
- Commenter ces résultats, tant sur un plan graphique que numérique lorsque cela se justifie.
- Émettre une **conclusion générale**.

---

## Correspondance avec les données du dépôt

| Sujet | Fichier(s) dans `data/` | Colonne / cible |
|---|---|---|
| Partie I — Weather History | `weatherHistory.csv` (96 453 lignes horaires) | 4e colonne = `Temperature (C)` |
| Partie II — digital_fraud_payment | `transactions_train.csv` (300 113 lignes), `transactions_test.csv` (99 887 lignes) | `is_fraud` (label connu) |
