# 🏛️ Graham Value Screener v3 — station d'analyse fondamentale

Application web locale (Streamlit) d'analyse fondamentale institutionnelle pour
un **Compte-Titres Ordinaire (CTO)** français :

- **Value (Benjamin Graham)** : 7 critères, Nombre de Graham
  `√(22,5 × BPA₃ans × Actif net par action)`, marge de sécurité ;
- **Qualité anti-value-trap** : Piotroski F-Score (/9), ROIC moyen 3 ans,
  stabilité des marges et détection des cycliques ;
- **Multi-marchés** : États-Unis (Finviz) + Europe (SBF 120 / CAC 40 & DAX).

## Installation et lancement

```bash
git clone https://github.com/maximindesachy/Graham
cd Graham
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`.

> ⚠️ **Mise à jour depuis la v2** : le projet a été refondu
> (`screener_finviz.py` n'existe plus). Si tu avais déjà cloné le dépôt :
>
> ```bash
> git pull origin main
> pip install -r requirements.txt --upgrade
> ```
>
> puis redémarre Streamlit (Ctrl+C puis `streamlit run app.py`).

## Architecture (4 modules)

1. **`universe_loader.py`** — univers de titres candidats :
   - `US - Finviz` : pré-filtrage du screener public (cap > seuil, P/E < 20,
     P/B < 2.5, current ratio > 1.3), max 60 tickers, fallback scraping ;
   - `Europe - SBF 120 & DAX` : parsing dynamique des tableaux Wikipedia
     (CAC 40 / SBF 120 côté Paris, DAX côté Francfort) + liste de secours
     de 106 valeurs françaises et allemandes ;
   - `Liste personnalisée` : tickers séparés par des virgules.
2. **`quality_metrics.py`** — filtre Qualité :
   - **Piotroski F-Score (/9)** : rentabilité (ROA, OCF, accruals), levier
     (dette LT/actif, current ratio, émission d'actions), efficience
     (marge brute, rotation des actifs) ;
   - **ROIC moyen 3 ans** : NOPAT / capital investi, taux d'imposition
     effectif borné entre 15 % et 30 % ;
   - **Détection des cycliques** : coefficient de variation de la marge
     opérationnelle > 0,30 ou industries cycliques (Marine Shipping,
     Oil & Gas, Residential Construction, Metals & Mining, Auto
     Manufacturers).
3. **`graham_analyzer.py`** — audit Graham fiabilisé :
   - conversion automatique des devises (`currency` vs `financialCurrency`,
     taux spot Yahoo + fallback 5 jours, rejet explicite sinon) ;
   - P/B et Valeur de Graham calculés sur un actif net par action cohérent :
     `(Total Assets − Total Liabilities − Preferred Stock) / Shares` ;
   - déduplication des titres quasi homonymes (ex. CENT/CENTA) par volume
     moyen le plus élevé ;
   - banques et assurances exclues automatiquement (Financial Services).
4. **`app.py`** — interface Streamlit multi-onglets :
   - **Onglet Screener** : KPIs, tableau trié par score synthétique
     (40 % marge de sécurité + 30 % score Graham + 30 % Piotroski), badges
     (`Value Moderne`, `Rachats d'actions`, `Risque Cyclique`), export
     watchlist CSV ;
   - **Onglet Tear Sheet** : 4 graphiques Plotly (CA & marge op., FCF vs
     bénéfice net, actions en circulation, trésorerie vs dette), grille
     d'audit détaillée (7 règles Graham + 9 points Piotroski), points de
     vérification dynamiques avant achat.

## Adaptations CTO (fiscalité française)

- **Value Moderne** : P/B > 1,5 mais EV/FCF ≤ 15 et ROIC ≥ 12 % — les
  immatériels chers au bilan sont compensés par une génération de cash-flow.
- **Rachats d'actions** : diminution du nombre d'actions sur 3 exercices —
  non fiscalisés au PFU tant qu'aucune vente n'intervient.

## Profils d'investisseur

| Profil | Cap. min | PER₃ max | P/B max | Graham min | Piotroski min |
|---|---|---|---|---|---|
| Défensif | 2 Md$ | 15 | 1,5 | 5/7 | 6/9 |
| Entreprenant | 300 M$ | 15 | 1,5 | 4/7 | 5/9 |
| Quality-Value Hybride | 1 Md$ | 18 | 2,0 | 5/7 | 7/9 |

## Robustesse

- Cache `@st.cache_data(ttl=3600)` sur toutes les requêtes réseau : les
  curseurs ne relancent aucun téléchargement.
- Fallbacks systématiques sur les clés comptables `yfinance` : un bilan
  incomplet ne fait jamais planter l'application.
- Barre de progression pendant le téléchargement des bilans.

## Avertissement

Outil pédagogique d'analyse fondamentale. Ne constitue pas un conseil en
investissement. Données Yahoo Finance, Finviz et Wikipedia, susceptibles
d'erreurs ou de retards.
