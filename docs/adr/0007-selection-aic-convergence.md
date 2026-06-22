# ADR 0007 — Sélection AIC parmi les modèles convergés uniquement

- **Date :** 2026-06-22
- **Statut :** Accepté
- **Périmètre :** Rendu 2 — Notebook `Série temporelle` (grille ARMA, section 11)

## Contexte

La grille ARMA teste 25 combinaisons (p, q) ∈ {0,…,4}² sur la série différenciée. Plusieurs ordres élevés (ex. ARMA(4,0,4), ARMA(3,0,3)) produisent un **AIC très bas** mais une optimisation par maximum de vraisemblance **non convergée** (`ConvergenceWarning`, `mle_retvals["converged"] == False`).

Sélectionner le modèle au seul critère de l'AIC minimal, sans vérifier la convergence, retient un modèle **statistiquement instable** dont les coefficients et les prévisions ne sont pas fiables.

## Décision

Dans `grid_search_arma_aic()` :

1. Enregistrer pour chaque combinaison : `AIC`, `BIC`, et le booléen `converged`.
2. Trier toutes les combinaisons par AIC croissant (tableau complet affiché).
3. Sélectionner le **meilleur modèle** comme la ligne avec l'**AIC minimal parmi les modèles convergés**.
4. Si aucun modèle ne converge, retomber sur le meilleur AIC brut avec un avertissement explicite.

Résultat obtenu : **ARMA(4,0,2)** (AIC = 1356,16, convergé) plutôt que ARMA(4,0,4) (AIC plus bas mais non convergé).

## Alternatives envisagées

1. **AIC minimal sans filtre** — simple mais retient des modèles non fiables (rejeté après observation des `ConvergenceWarning`).
2. **Critère BIC à la place de l'AIC** — pénalise davantage la complexité ; cohérent mais non demandé par le TP (qui cite explicitement l'AIC).
3. **Réduire la grille à p, q ≤ 2** — évite les non-convergences mais ne respecte pas la consigne « jusqu'à 5 valeurs » pour AR et MA.

## Conséquences

- **Positives** :
  - Le modèle retenu est **exploitable** pour l'ajustement, les graphiques et les prévisions.
  - Le tableau AIC reste complet : l'évaluateur voit toutes les combinaisons, y compris les non convergées.
  - Argumentation pédagogique renforcée : AIC seul ne suffit pas, il faut vérifier la convergence.
- **Négatives** :
  - Le meilleur modèle convergé n'a pas l'AIC absolu minimal du tableau — il faut l'expliquer dans le commentaire (fait en section 11).

## Lien

Fonction `grid_search_arma_aic()` et commentaire de la section 11 du notebook `TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb`.
