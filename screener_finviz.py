"""
Étape 1 — Pré-filtrage rapide des tickers candidats via le screener Finviz.

Deux stratégies, essayées dans cet ordre :
1. La bibliothèque `finvizfinance` (wrapper propre du screener public).
2. Un scraping minimal avec `requests` + `BeautifulSoup` sur la même URL publique,
   utilisé en secours si la bibliothèque est absente ou cassée (Finviz change
   régulièrement son HTML).

Aucune clé API n'est nécessaire : le screener Finviz est public et gratuit.
"""

from __future__ import annotations

import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

MAX_TICKERS = 50

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Filtres Finviz (valeurs texte acceptées par finvizfinance) + codes d'URL
# équivalents pour le fallback scraping.
DEFENSIVE_FILTERS = {
    "Market Cap.": "+Mid (over $2bln)",
    "P/E": "Low (<15)",
    "P/B": "Under 2",
    "Current Ratio": "Over 1.5",
}

ENTREPRENEUR_FILTERS = {
    "Market Cap.": "+Small (over $300mln)",
    "P/E": "Under 20",
    "P/B": "Under 3",
    "Current Ratio": "Over 1.5",
}

# Codes du paramètre `f=` de l'URL publique du screener.
FILTER_CODES = {
    ("Market Cap.", "+Mid (over $2bln)"): "cap_midover",
    ("Market Cap.", "+Small (over $300mln)"): "cap_smallover",
    ("P/E", "Low (<15)"): "fa_pe_low",
    ("P/E", "Under 20"): "fa_pe_u20",
    ("P/B", "Under 2"): "fa_pb_u2",
    ("P/B", "Under 3"): "fa_pb_u3",
    ("Current Ratio", "Over 1.5"): "fa_curratio_o1.5",
}


def build_f_param(filters: dict[str, str]) -> str:
    """Construit la valeur du paramètre `f=` de l'URL Finviz."""
    parts = []
    for key, value in filters.items():
        code = FILTER_CODES.get((key, value))
        if code is None:
            raise ValueError(f"Filtre Finviz inconnu : {key} = {value}")
        parts.append(code)
    return ",".join(parts)


# ---------------------------------------------------------------------------
# Stratégie 1 : finvizfinance
# ---------------------------------------------------------------------------

def _screen_with_finvizfinance(filters: dict[str, str]) -> pd.DataFrame:
    from finvizfinance.screener.overview import Overview

    overview = Overview()
    overview.set_filter(filters_dict=filters)
    df = overview.screener_view(order="Market Cap.", verbose=0)
    if df is None:
        return pd.DataFrame()
    return df


# ---------------------------------------------------------------------------
# Stratégie 2 : scraping direct (fallback)
# ---------------------------------------------------------------------------

def _screen_with_requests(filters: dict[str, str]) -> pd.DataFrame:
    """Scrape la vue 'Overview' (v=111) du screener, page par page."""
    f_param = build_f_param(filters)
    url = f"https://finviz.com/screener.ashx?v=111&f={f_param}"

    rows: list[dict] = []
    page = 1
    with requests.Session() as session:
        session.headers.update(HEADERS)
        while page <= 5:  # 5 pages x ~20 lignes suffit largement pour 50 tickers
            resp = session.get(url, params={"r": page} if page > 1 else {}, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            table = (
                soup.find("table", class_="styled-table-full")
                or soup.find("table", id="screener-0")
            )
            if table is None:
                break
            headers = [th.get_text(strip=True) for th in table.find_all("th")]
            body_rows = table.find_all("tr")[1:]
            added = 0
            for tr in body_rows:
                cells = [td.get_text(strip=True) for td in tr.find_all("td")]
                if not cells or len(cells) != len(headers):
                    continue
                rows.append(dict(zip(headers, cells)))
                added += 1
            if added == 0 or len(rows) >= MAX_TICKERS:
                break
            page += 25
            time.sleep(0.3)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# API publique du module
# ---------------------------------------------------------------------------

def get_candidate_tickers(profile: str = "defensif") -> pd.DataFrame:
    """Retourne un DataFrame de candidats (max `MAX_TICKERS`).

    Colonnes attendues : Ticker, Company, Sector, Industry, Country, Price,
    Market Cap, P/E, P/B, ... (colonnes Finviz de la vue Overview).
    Lève une RuntimeError si les deux stratégies échouent.
    """
    filters = DEFENSIVE_FILTERS if profile == "defensif" else ENTREPRENEUR_FILTERS

    errors: list[str] = []

    try:
        df = _screen_with_finvizfinance(filters)
        if df is not None and not df.empty:
            return df.head(MAX_TICKERS).copy()
        errors.append("finvizfinance : résultat vide")
    except Exception as exc:  # noqa: BLE001 — survivre à tout changement Finviz
        errors.append(f"finvizfinance : {exc}")

    try:
        df = _screen_with_requests(filters)
        if not df.empty:
            return df.head(MAX_TICKERS).copy()
        errors.append("scraping requests : résultat vide")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"scraping requests : {exc}")

    raise RuntimeError(
        "Impossible d'interroger le screener Finviz. Détails : " + " | ".join(errors)
    )


def normalize_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise les noms de colonnes et restreint aux colonnes utiles."""
    if df.empty:
        return df
    rename = {}
    for col in df.columns:
        low = col.strip().lower()
        if low in {"ticker", "symbol"}:
            rename[col] = "Ticker"
        elif low in {"company", "company name", "name"}:
            rename[col] = "Company"
        elif low == "sector":
            rename[col] = "Sector"
        elif low == "industry":
            rename[col] = "Industry"
        elif low == "country":
            rename[col] = "Country"
        elif low == "price":
            rename[col] = "Price"
        elif low == "market cap":
            rename[col] = "Market Cap"
        elif low == "p/b":
            rename[col] = "P/B"
        elif low == "p/e":
            rename[col] = "P/E"
    df = df.rename(columns=rename)
    if "Ticker" not in df.columns:
        raise RuntimeError("Colonne 'Ticker' introuvable dans la réponse Finviz.")
    keep = [c for c in ["Ticker", "Company", "Sector", "Industry", "Country",
                        "Price", "Market Cap", "P/E", "P/B"] if c in df.columns]
    df = df[keep].copy()
    df["Ticker"] = df["Ticker"].astype(str).str.strip()
    return df.drop_duplicates(subset="Ticker").reset_index(drop=True)
