#!/usr/bin/env python3
"""Génère le notebook TP série temporelle."""
import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "TP_DS_CLAVERIE_Paul_Serie_Temporelle.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [text],
    }


cells = [
    md(
        """# TP — Machine Learning : **Série temporelle univariée**

> **NOM :** CLAVERIE — **PRÉNOM :** Paul  
> **Année :** 2025/2026  
> **Formation :** M1 DS — EFREI  
> **Enseignant :** Arnaud Cueille  
> **Dataset :** `airline-passengers.csv` (série mensuelle 1949–1960, 144 observations)  
> **Cible :** `Passengers` (nombre de passagers aériens)

---

## Objectif pédagogique

Ce notebook suit le cours **« Machine Learning — Série temporelle univariée »** et répond au **TP final** : construire un algorithme qui teste jusqu'à **5 valeurs** pour les ordres **AR (p)** et **MA (q)**, place les **AIC** dans un tableau et sélectionne automatiquement le meilleur modèle **ARMA(p, 0, q)**.

Pipeline couvert :

1. **Décomposition** saisonnière (additive / multiplicative).
2. **Autocorrélation** (graphique pandas + ACF statsmodels).
3. **Stationnarité** (test ADF + différenciation).
4. **Détection de la saisonnalité** (lecture graphique + ACF).
5. **Préparation** de la série (audit, doublons, stratégies de gestion des manquants).
6. **Modèles AR / MA / ARMA** sur série simulée puis sur la série réelle stationnarisée.
7. **Sélection automatique** du meilleur ARMA par grille d'AIC (TP).

Chaque étape est commentée comme exigé par le barème (*argumentation systématique*).

> Ce notebook contient **un exemple volontairement non exploitable** (section 12) : ajuster un ARMA(4,4) sur la série brute non stationnaire."""
    ),
    md("## 1. Imports & configuration"),
    code(
        """import io
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from statsmodels.tools.sm_exceptions import ConvergenceWarning

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="No frequency information was provided")
np.random.seed(42)

from pandas.plotting import autocorrelation_plot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller

import statsmodels

MONTHLY_FREQ = "MS"


def ensure_monthly_freq(series, freq=MONTHLY_FREQ):
    """Garantit une fréquence DatetimeIndex explicite (évite ValueWarning statsmodels)."""
    s = series.dropna().copy()
    if isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.DatetimeIndex(s.index, freq=freq)
    return s

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)
pd.set_option("display.max_columns", 20)

print("Environnement prêt — versions :")
print(f"  numpy       : {np.__version__}")
print(f"  pandas      : {pd.__version__}")
print(f"  statsmodels : {statsmodels.__version__}")"""
    ),
    md(
        """## 2. Chargement du dataset

La série **Airline Passengers** (Box & Jenkins, 1949–1960) est un classique pédagogique : tendance croissante + saisonnalité annuelle (période = 12 mois). Le bloc ci-dessous est compatible **Google Colab** (upload) et local (`data/`)."""
    ),
    code(
        """URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
CSV_NAME = "airline-passengers.csv"


def find_csv(name: str) -> str:
    for candidate in [name, f"data/{name}", f"../data/{name}", f"../{name}"]:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Fichier {name} introuvable — uploadez-le dans Colab ou placez-le dans data/")


try:
    from google.colab import files

    uploaded = files.upload()
    raw = pd.read_csv(io.BytesIO(uploaded[CSV_NAME]))
except (ImportError, ModuleNotFoundError, KeyError):
    raw = pd.read_csv(find_csv(CSV_NAME))

raw["Month"] = pd.to_datetime(raw["Month"])
raw = raw.set_index("Month").sort_index().asfreq(MONTHLY_FREQ)
data = raw.copy()

print(f"Dataset chargé — {data.shape[0]} observations × {data.shape[1]} variable(s)")
print(f"Période : {data.index.min().date()} → {data.index.max().date()}")
print(f"Fréquence index : {data.index.freq}")
data.head()"""
    ),
    md(
        """## 3. Décomposition saisonnière

La décomposition sépare la série en trois composantes :

- **Trend** : tendance générale (régression positive, négative ou nulle).
- **Seasonal** : motif qui se répète à intervalle régulier.
- **Resid** : variabilité résiduelle après retrait de la tendance et de la saisonnalité.

On compare le modèle **multiplicatif** (amplitude saisonnière croissante avec la tendance) et **additif** (amplitude constante)."""
    ),
    code(
        """result_mult = seasonal_decompose(data["Passengers"], model="multiplicative", period=12)
result_mult.plot()
plt.suptitle("Décomposition multiplicative — Airline Passengers", y=1.02)
plt.tight_layout()
plt.show()"""
    ),
    code(
        """result_add = seasonal_decompose(data["Passengers"], model="additive", period=12)
result_add.plot()
plt.suptitle("Décomposition additive — Airline Passengers", y=1.02)
plt.tight_layout()
plt.show()"""
    ),
    md(
        """### Commentaire — décomposition

| Composante | Observation sur AirPassengers |
|---|---|
| **Trend** | Tendance **positive** nette : le trafic aérien augmente de 1949 à 1960. |
| **Seasonal** | Saisonnalité **annuelle** (période 12) : pics estivaux, creux hivernaux. L'amplitude des oscillations **grandit** avec la tendance → le modèle **multiplicatif** est plus adapté. |
| **Resid** | Résidus relativement faibles ; quelques pics isolés (événements non modélisés). |

> **Point cours** : si les résidus montrent une **nouvelle saisonnalité**, il faut relancer une analyse identique sur les résidus (décomposition récursive)."""
    ),
    md(
        """## 4. Autocorrélation

L'autocorrélation mesure la corrélation d'une série **avec elle-même** à différents décalages (*lags*). Elle révèle la **mémoire** temporelle : les valeurs passées influencent les valeurs futures.

> **Rappel** : corrélation ≠ causalité. Une forte corrélation n'implique pas une relation de cause à effet."""
    ),
    code(
        """autocorrelation_plot(data["Passengers"])
plt.title("Autocorrélation (pandas) — Passengers")
plt.tight_layout()
plt.show()"""
    ),
    code(
        """fig, ax = plt.subplots(figsize=(12, 5))
plot_acf(data["Passengers"], lags=40, ax=ax)
ax.set_title("ACF — 40 premiers lags (zone bleue = IC 95 %)")
plt.tight_layout()
plt.show()"""
    ),
    md(
        """### Commentaire — autocorrélation

- L'ACF décroît **lentement** et reste significative sur de nombreux lags → signe classique de **non-stationnarité** (tendance).
- Des **pics réguliers** aux lags 12, 24, 36… confirment la **saisonnalité annuelle** (12 mois).
- Toute barre dépassant la zone bleue indique une corrélation **statistiquement significative** à ce lag."""
    ),
    md("## 5. Test de stationnarité (ADF)"),
    code(
        """def test_stationnarite(serie, nom="Série"):
    result = adfuller(serie.dropna())
    print(f"\\n=== Test ADF — {nom} ===")
    print(f"Statistique ADF : {result[0]:.4f}")
    print(f"p-value         : {result[1]:.4f}")
    for key, value in result[4].items():
        print(f"Seuil {key:>8s} : {value:.4f}")
    if result[1] < 0.05:
        print("→ Conclusion : STATIONNAIRE (p-value < 0.05)")
    else:
        print("→ Conclusion : NON STATIONNAIRE → différencier (data.diff())")
    return result[1]


pval_raw = test_stationnarite(data["Passengers"], "Passengers brute")"""
    ),
    md(
        """### Commentaire — stationnarité

Une série est **stationnaire** si :

1. Sa **moyenne** est constante dans le temps.
2. Sa **variance** est constante.
3. Sa **covariance** ne dépend que du lag, pas du temps.

La série brute est **non stationnaire** (tendance + variance croissante). On applique une **différenciation d'ordre 1** pour retirer la tendance, puis on reteste."""
    ),
    code(
        """data["diff1"] = data["Passengers"].diff()
pval_diff = test_stationnarite(data["diff1"], "Passengers différenciée (d=1)")

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
data["Passengers"].plot(ax=axes[0], color="steelblue", title="Série brute (non stationnaire)")
data["diff1"].plot(ax=axes[1], color="darkorange", title="Série différenciée d=1")
plt.tight_layout()
plt.show()"""
    ),
    md("## 6. Détection de la saisonnalité"),
    code(
        """data["Passengers"].plot(figsize=(10, 4), title="Lecture graphique — période saisonnière ≈ 12 mois")
plt.ylabel("Passengers")
plt.tight_layout()
plt.show()"""
    ),
    code(
        """acf_vals, confint = acf(data["Passengers"], nlags=40, alpha=0.05)
acf_df = pd.DataFrame({
    "lag": range(len(acf_vals)),
    "acf": acf_vals,
    "confint_lower": confint[:, 0],
    "confint_upper": confint[:, 1],
})
acf_df["significant"] = (acf_df["acf"] < acf_df["confint_lower"]) | (acf_df["acf"] > acf_df["confint_upper"])
print(acf_df.head(15).to_string(index=False))"""
    ),
    code(
        """def is_lag_significant(series, lag, nlags=None, alpha=0.05):
    if nlags is None:
        nlags = max(lag, 40)
    acf_values, conf = acf(series.dropna(), nlags=nlags, alpha=alpha)
    acf_k = acf_values[lag]
    lower_k, upper_k = conf[lag]
    is_sig = (acf_k < lower_k) or (acf_k > upper_k)
    return acf_k, lower_k, upper_k, is_sig


seasonal_lags = []
for lag in range(1, 41):
    _, _, _, sig = is_lag_significant(data["Passengers"], lag=lag, nlags=40)
    if sig and lag % 12 == 0:
        seasonal_lags.append(lag)

print("Lags multiples de 12 significatifs (saisonnalité annuelle) :", seasonal_lags or "aucun détecté")

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(acf_df["lag"], acf_df["acf"], width=0.3, color="steelblue", alpha=0.8, label="ACF")
ax.fill_between(acf_df["lag"], acf_df["confint_lower"], acf_df["confint_upper"],
                color="skyblue", alpha=0.5, label="Zone bleue (IC 95 %)")
ax.axhline(0, color="black", linewidth=0.8)
for lag in [12, 24, 36]:
    ax.axvline(lag, color="crimson", linestyle="--", alpha=0.5)
ax.legend()
ax.set_title("ACF avec lags saisonniers (12, 24, 36)")
plt.tight_layout()
plt.show()"""
    ),
    md(
        """### Commentaire — saisonnalité

- Graphiquement, le motif se répète tous les **12 mois** → période saisonnière = **12**.
- L'ACF confirme des pics significatifs aux lags **12, 24, 36** (multiples de la période).
- Pour la modélisation ARMA ci-dessous, on travaille sur la série **différenciée** (tendance retirée) ; la saisonnalité résiduelle sera gérée implicitement par les ordres AR/MA."""
    ),
    md(
        """## 7. Série univariée vs multivariée

| Type | Définition | Analyses |
|---|---|---|
| **Univariée** | 1 variable | tendance, saisonnalité, résidus, autocorrélation |
| **Bivariée / multivariée** | 2+ variables | idem par variable + corrélation croisée entre paires |

On illustre le passage univarié → bivarié avec une température fictive corrélée à la saison."""
    ),
    code(
        """data_uni = data[["Passengers"]].copy()
data_uni["Passengers"].plot(title="Série univariée : Passengers")
plt.tight_layout()
plt.show()

data_multi = data_uni.copy()
data_multi["Temperature"] = 20 + 10 * np.sin(np.linspace(0, 12 * 12, len(data_multi)))
data_multi.plot(title="Série bivariée : Passengers + Température fictive")
plt.tight_layout()
plt.show()

print(f"Corrélation Passengers / Temperature : {data_multi.corr().iloc[0, 1]:.3f}")"""
    ),
    md("## 8. Préparation et nettoyage de la série"),
    code(
        """print("=== Aperçu ===")
print(data.head())
print("\\n=== Valeurs manquantes ===")
print(data.isnull().sum())
print("\\n=== Doublons d'index ===")
print(data.index.duplicated().sum())
print("\\n=== Statistiques descriptives ===")
print(data["Passengers"].describe())"""
    ),
    md(
        """### Stratégies de gestion des données caractéristiques

Le dataset est **propre** (pas de manquants, pas de doublons). On documente néanmoins les stratégies vues en cours :

| Stratégie | Usage |
|---|---|
| **Suppression** (`dropna`) | Radicale — perte d'information |
| **Valeur fixe** (`fillna(0)`) | Simple mais peut biaiser |
| **Interpolation linéaire** | Entre deux points connus |
| **Interpolation temporelle** | Respecte l'axe temps |
| **ffill / bfill** | Dernière / prochaine valeur connue |
| **Réindexation** | Régulariser une fréquence (ex. quotidienne) |

Ici, **aucune intervention** n'est nécessaire ; on conserve la série intacte."""
    ),
    code(
        """# Contrôles post-nettoyage (série inchangée car déjà propre)
assert data["Passengers"].isnull().sum() == 0
assert not data.index.duplicated().any()
print("Contrôles OK — série prête pour la modélisation.")"""
    ),
    md("## 9. Modèles AR, MA et ARMA (série simulée)"),
    md(
        """On génère une série **AR(1)** stationnaire (φ = 0.8) pour illustrer les modèles avant de les appliquer aux données réelles.

- **AR(p)** : Auto-Régressif — valeur actuelle fonction des p valeurs passées.
- **MA(q)** : Moyenne Mobile — valeur actuelle fonction des q chocs passés.
- **ARMA(p, q)** : combinaison des deux ; ordre noté `(p, d, q)` avec **d = 0** ici."""
    ),
    code(
        """n = 200
eps = np.random.normal(0, 1, n)
X = [0.0]
for t in range(1, n):
    X.append(0.8 * X[t - 1] + eps[t])

sim = pd.Series(X, name="valeur")

plt.figure(figsize=(10, 4))
plt.plot(sim.values, color="steelblue")
plt.title("Série simulée AR(1) — φ = 0.8")
plt.tight_layout()
plt.show()"""
    ),
    code(
        """model_ar = AutoReg(sim, lags=1).fit()
print("=== AutoReg AR(1) ===")
print(model_ar.summary().tables[1])

model_ma = ARIMA(sim, order=(0, 0, 1)).fit()
print("\\n=== ARIMA MA(1) — order=(0,0,1) ===")
print(model_ma.summary().tables[1])

model_arma = ARIMA(sim, order=(1, 0, 1)).fit()
print("\\n=== ARIMA ARMA(1,1) — order=(1,0,1) ===")
print(model_arma.summary().tables[1])"""
    ),
    code(
        """plt.figure(figsize=(10, 4))
plt.plot(sim.values, label="Série réelle")
plt.plot(model_arma.fittedvalues, color="crimson", label="Ajusté ARMA(1,0,1)")
plt.legend()
plt.title("Ajustement ARMA(1,0,1) sur série simulée")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plot_acf(sim, ax=axes[0], lags=30)
axes[0].set_title("ACF")
plot_pacf(sim, ax=axes[1], lags=30)
axes[1].set_title("PACF")
plt.tight_layout()
plt.show()"""
    ),
    md(
        """### Commentaire — AR / MA / ARMA simulé

- L'**ACF** décroît progressivement ; la **PACF** coupe après le lag 1 → signature d'un **AR(1)**.
- Le modèle ARMA(1,0,1) s'ajuste bien ; l'AIC permettra de choisir objectivement entre les ordres."""
    ),
    md(
        """## 10. Tableau de bord technique

Synthèse des indicateurs clés après analyse et préparation."""
    ),
    code(
        """dashboard = pd.DataFrame({
    "Indicateur": [
        "Observations",
        "Période",
        "Moyenne Passengers",
        "Écart-type Passengers",
        "Min / Max",
        "Valeurs manquantes",
        "Doublons",
        "ADF p-value (brute)",
        "ADF p-value (diff 1)",
        "Période saisonnière",
        "Modèle décomposition retenu",
    ],
    "Valeur": [
        len(data),
        f"{data.index.min().date()} → {data.index.max().date()}",
        f"{data['Passengers'].mean():.1f}",
        f"{data['Passengers'].std():.1f}",
        f"{data['Passengers'].min():.0f} / {data['Passengers'].max():.0f}",
        int(data['Passengers'].isnull().sum()),
        int(data.index.duplicated().sum()),
        f"{pval_raw:.4f}",
        f"{pval_diff:.4f}",
        "12 mois",
        "Multiplicatif",
    ],
})
display(dashboard)"""
    ),
    md(
        """## 11. TP — Sélection automatique du meilleur ARMA par AIC

**Consigne :** tester jusqu'à **5 valeurs** pour **p** (AR) et **5 valeurs** pour **q** (MA), **sans varier d** (différenciation fixée à 0 car la série est déjà différenciée manuellement). Placer les **AIC** dans un tableau et déterminer le meilleur modèle.

| Paramètre | Plage testée |
|---|---|
| **p** (AR) | 0, 1, 2, 3, 4 |
| **q** (MA) | 0, 1, 2, 3, 4 |
| **d** | 0 (fixe — non optimisé) |

**Série modélisée :** `diff1` (Passengers différenciée, stationnaire)."""
    ),
    code(
        """def grid_search_arma_aic(series, max_p=5, max_q=5, d=0):
    \"\"\"Grille ARMA(p,d,q) — max 5 valeurs pour p et q, d fixe.\"\"\"
    results = []
    clean = ensure_monthly_freq(series)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(max_p):
            for q in range(max_q):
                try:
                    model = ARIMA(clean, order=(p, d, q)).fit()
                    converged = bool(model.mle_retvals.get("converged", True))
                    results.append({
                        "p": p,
                        "d": d,
                        "q": q,
                        "order": f"({p},{d},{q})",
                        "AIC": model.aic,
                        "BIC": model.bic,
                        "converged": converged,
                    })
                except Exception as exc:
                    results.append({
                        "p": p, "d": d, "q": q,
                        "order": f"({p},{d},{q})",
                        "AIC": np.nan, "BIC": np.nan,
                        "converged": False,
                        "error": str(exc)[:80],
                    })
    df_results = pd.DataFrame(results).sort_values("AIC").reset_index(drop=True)
    valid = df_results.dropna(subset=["AIC"])
    converged = valid[valid["converged"]]
    if not converged.empty:
        best = converged.iloc[0]
    else:
        best = valid.iloc[0]
        print("⚠ Aucun modèle convergé — meilleur AIC brut retenu.")
    return df_results, best


serie_model = ensure_monthly_freq(data["diff1"])
aic_table, best_model = grid_search_arma_aic(serie_model, max_p=5, max_q=5, d=0)

print("=== Tableau AIC — toutes les combinaisons (p,q) ∈ [0..4]², d=0 ===")
display(aic_table)

print(f"\\n★ Meilleur modèle convergé (AIC minimal) : ARMA{best_model['order']}")
print(f"  AIC = {best_model['AIC']:.2f}  |  BIC = {best_model['BIC']:.2f}  |  converged = {best_model['converged']}")"""
    ),
    code(
        """# Heatmap AIC pour visualiser la grille
pivot_aic = aic_table.pivot(index="p", columns="q", values="AIC")
plt.figure(figsize=(8, 6))
sns.heatmap(pivot_aic, annot=True, fmt=".1f", cmap="YlOrRd_r", linewidths=0.5)
plt.title("Heatmap AIC — ARMA(p, 0, q) sur série différenciée")
plt.xlabel("q (MA)")
plt.ylabel("p (AR)")
plt.tight_layout()
plt.show()"""
    ),
    code(
        """best_p, best_q = int(best_model["p"]), int(best_model["q"])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    best_fit = ARIMA(ensure_monthly_freq(serie_model), order=(best_p, 0, best_q)).fit()

print(best_fit.summary())

fig, ax = plt.subplots(figsize=(12, 5))
serie_model.plot(ax=ax, label="Série différenciée (observée)", color="steelblue")
best_fit.fittedvalues.plot(ax=ax, label=f"Ajusté ARMA({best_p},0,{best_q})", color="crimson")
ax.legend()
ax.set_title(f"Meilleur modèle ARMA({best_p},0,{best_q}) — AIC = {best_fit.aic:.2f}")
plt.tight_layout()
plt.show()"""
    ),
    code(
        """# Prévisions sur 12 mois (horizon = 1 an)
forecast_steps = 12
forecast = best_fit.forecast(steps=forecast_steps)
last_date = serie_model.index[-1]
forecast_index = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=forecast_steps, freq="MS")

fig, ax = plt.subplots(figsize=(12, 5))
serie_model.iloc[-36:].plot(ax=ax, label="Historique différencié (3 ans)", color="steelblue")
forecast_series = pd.Series(forecast, index=forecast_index)
forecast_series.plot(ax=ax, label="Prévision +12 mois", color="darkorange", marker="o")
ax.legend()
ax.set_title("Prévisions ARMA sur la série différenciée")
plt.tight_layout()
plt.show()

print("Prévisions (série différenciée) :")
print(forecast_series.to_frame("forecast_diff"))"""
    ),
    md(
        """### Commentaire — sélection ARMA

- L'algorithme teste **25 combinaisons** (5×5) avec **d = 0** fixe, conformément à la consigne.
- Le critère **AIC** pénalise la complexité : on retient le modèle **convergé** avec l'**AIC le plus bas** (les modèles non convergés restent dans le tableau mais sont exclus du choix final).
- La heatmap montre visuellement les zones d'ordres favorables.
- Les prévisions portent sur la **série différenciée** ; pour retrouver les passagers bruts, il faudrait réintégrer la tendance et la saisonnalité (étape hors scope du TP AR/MA pur)."""
    ),
    md(
        """## 12. Exemple volontairement non exploitable — ARMA sur série brute

**Piège :** ajuster un ARMA(4,4) directement sur la série **non stationnaire** sans différenciation."""
    ),
    code(
        """try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bad_fit = ARIMA(ensure_monthly_freq(data["Passengers"]), order=(4, 0, 4)).fit()
    print(f"ARMA(4,0,4) sur série brute — AIC = {bad_fit.aic:.2f}")
    print("⚠ Ce modèle est NON EXPLOITABLE : la série n'est pas stationnaire (ADF p-value > 0.05).")
    print("  Les coefficients et l'AIC sont biaisés ; les prévisions divergeront.")
except Exception as e:
    print(f"Échec attendu ou instable : {e}")"""
    ),
    md(
        """### Pourquoi c'est mauvais

1. Le test **ADF** rejette la stationnarité sur la série brute.
2. Les hypothèses ARMA exigent une série **stationnaire** (ou une différenciation intégrée dans d).
3. Comparer l'AIC de ce modèle avec celui de la section 11 serait **trompeur**.

**Bonne pratique :** toujours tester la stationnarité **avant** la modélisation ARMA, et différencier si nécessaire (comme en section 5 et 11)."""
    ),
    md(
        """## 13. Synthèse

| Étape | Résultat clé |
|---|---|
| Décomposition | Tendance positive + saisonnalité 12 mois → modèle multiplicatif |
| Autocorrélation | Mémoire longue + pics aux lags 12, 24, 36 |
| Stationnarité | Brute : non stationnaire ; diff 1 : stationnaire |
| Préparation | Dataset propre, aucun nettoyage requis |
| AR/MA/ARMA | Illustré sur série simulée puis sur diff1 |
| **TP AIC** | Grille 5×5, meilleur modèle sélectionné automatiquement |

> Notebook prêt pour rendu Teams — **CLAVERIE Paul**, M1 DS, 2025/2026."""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.0",
        },
    },
    "cells": cells,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Notebook écrit : {NB_PATH} ({len(cells)} cellules)")
