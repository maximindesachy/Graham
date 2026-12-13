# 📊 Graham Value Screener — édition CTO

Application web locale (Streamlit) de stock picking « Value » selon la méthode
de Benjamin Graham (*L'Investisseur intelligent*), adaptée à un
Compte-Titres Ordinaire (CTO) moderne.

## Installation et lancement

```bash
cd Graham
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`.

## Architecture

1. **Étape 1 — `screener_finviz.py`** : pré-filtrage rapide via le screener
   public Finviz (gratuit, sans clé API) : capitalisation > 2 B$ (Défensif)
   ou > 300 M$ (Entreprenant), P/E, P/B, current ratio. Bibliothèque
   `finvizfinance` avec fallback scraping `requests` + `BeautifulSoup`.
   Maximum 50 tickers.
2. **Étape 2 — `graham_analyzer.py`** : audit approfondi `yfinance`
   (`income_stmt`, `balance_sheet`, `cashflow`, `info`) avec fonctions
   utilitaires à fallbacks (les libellés comptables varient selon les
   entreprises). Calcul du score sur 7 critères, du **Nombre de Graham**
   `√(22,5 × BPA₃ans × Actif net par action)` et de la **marge de sécurité**.
3. **`app.py`** : interface Streamlit — profils Défensif/Entreprenant,
   curseurs de seuils, tableau trié par marge de sécurité, fiche détaillée
   critère par critère, graphiques CA / Free Cash-Flow, export CSV.

## Les 7 critères de score

1. Taille minimale (cap ≥ 2 Md$ défensif / 300 M$ entreprenant)
2. Liquidité générale : actif courant / passif courant ≥ 2
3. Solidité du bilan : dette LT ≤ fonds de roulement net
   (banques et assurances exclues automatiquement)
4. Bénéfice net positif sur les 3–4 derniers exercices
5. Prix / BPA moyen 3 ans ≤ 15
6. P/B ≤ 1,5 et PER₃ans × P/B ≤ 22,5
7. Adaptations CTO : EV/FCF ≤ 15 (« Value moderne ») et/ou rachats d'actions
   (efficience fiscale CTO)

## Robustesse

- Cache `@st.cache_data(ttl=3600)` : déplacer un curseur ne relance aucun
  appel réseau.
- Pause de 0,2 s entre les requêtes `yfinance` + barre de progression.
- Une donnée manquante sur un ticker ne fait jamais planter l'application.

## Avertissement

Outil pédagogique d'analyse fondamentale. Ne constitue pas un conseil en
investissement. Données Yahoo Finance et Finviz, susceptibles d'erreurs ou
de retards.
