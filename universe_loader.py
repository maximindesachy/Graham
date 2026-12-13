"""
Chargement des univers de titres candidats.

Trois sources sélectionnables depuis l'interface :

1. ``US - Finviz`` : pré-filtrage du screener public Finviz (cap > seuil,
   P/E < 20, P/B < 2.5, current ratio > 1.3), max 60 tickers. Bibliothèque
   `finvizfinance` avec fallback scraping `requests` + `BeautifulSoup`.
2. ``Europe - SBF 120 & DAX`` : parsing dynamique des tableaux Wikipedia
   (SBF 120 / CAC 40 côté Paris, DAX côté Francfort) via `pandas.read_html`
   avec un User-Agent standard ; liste de secours codée en dur (60+ valeurs
   françaises et allemandes majeures) si le scraping échoue.
3. ``Liste personnalisée`` : tickers séparés par des virgules / sauts de ligne.

Aucune clé API : tout est public et gratuit.
"""

from __future__ import annotations

import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

MAX_US_TICKERS = 60

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Valeurs texte exactes attendues par finvizfinance (vérifiées à l'exécution).
FINVIZ_CAP_BUCKETS = [
    (10_000_000_000.0, "+Large (over $10bln)"),
    (2_000_000_000.0, "+Mid (over $2bln)"),
    (300_000_000.0, "+Small (over $300mln)"),
    (0.0, "+Micro (over $50mln)"),
]

FILTER_CODES = {
    ("Market Cap.", "+Large (over $10bln)"): "cap_largeover",
    ("Market Cap.", "+Mid (over $2bln)"): "cap_midover",
    ("Market Cap.", "+Small (over $300mln)"): "cap_smallover",
    ("Market Cap.", "+Micro (over $50mln)"): "cap_microover",
    ("P/E", "Under 20"): "fa_pe_u20",
    ("P/B", "Under 3"): "fa_pb_u3",
    ("Current Ratio", "Over 1"): "fa_curratio_o1",
}

UNIVERSE_US = "US - Finviz"
UNIVERSE_EUROPE = "Europe - SBF 120 & DAX"
UNIVERSE_CUSTOM = "Liste personnalisée"

# Liste de secours : valeurs majeures françaises et allemandes (>= 60 tickers).
EUROPE_FALLBACK_TICKERS = [
    # --- France (SBF 120 / grandes valeurs) ---
    "DG.PA", "SAF.PA", "MC.PA", "OR.PA", "BNP.PA", "CAP.PA", "VIE.PA",
    "EN.PA", "HO.PA", "TTE.PA", "SAN.PA", "SU.PA", "AI.PA", "LR.PA",
    "SGO.PA", "ML.PA", "RI.PA", "PUB.PA", "VIV.PA", "ALO.PA", "RNO.PA",
    "STMPA.PA", "KER.PA", "ORA.PA", "ENGI.PA", "CA.PA", "AC.PA", "ADP.PA",
    "AKE.PA", "AM.PA", "ATO.PA", "BB.PA", "BEN.PA", "BIM.PA", "BOL.PA",
    "BVI.PA", "COFA.PA", "COV.PA", "DBG.PA", "DEC.PA", "EDEN.PA", "EL.PA",
    "ELIS.PA", "ERF.PA", "ETL.PA", "EUR.PA", "FDJ.PA", "FGR.PA", "FNAC.PA",
    "FR.PA", "GFC.PA", "GTT.PA", "ICAD.PA", "ILD.PA", "NK.PA", "ING.PA",
    "IPN.PA", "IPS.PA", "JCD.PA", "KOF.PA", "LNA.PA", "MMB.PA", "NEX.PA",
    "NXI.PA", "OPM.PA", "ORP.PA", "RCO.PA", "RF.PA", "RUI.PA", "SCR.PA",
    "SESG.PA", "SK.PA", "SOI.PA", "SOP.PA", "SPIE.PA", "SW.PA", "TEP.PA",
    "TFI.PA", "TRI.PA", "UBI.PA", "VAC.PA", "VK.PA", "WLN.PA",
    # --- Allemagne (DAX / grandes valeurs) ---
    "ALV.DE", "BAS.DE", "BAYN.DE", "BMW.DE", "CON.DE", "DBK.DE", "DHL.DE",
    "DTE.DE", "EOAN.DE", "FRE.DE", "HEI.DE", "HEN3.DE", "IFX.DE", "MBG.DE",
    "MRK.DE", "MTX.DE", "MUV2.DE", "RWE.DE", "SAP.DE", "SIE.DE", "VOW3.DE",
]

WIKI_FR_PAGES = [
    "https://fr.wikipedia.org/wiki/SBF_120",
    "https://fr.wikipedia.org/wiki/CAC_40",
    "https://fr.wikipedia.org/wiki/CAC_Next_60",
]
WIKI_DE_PAGES = ["https://en.wikipedia.org/wiki/DAX"]

_TICKER_COL_NAMES = {"ticker", "ticker symbol", "symbol", "mnemo", "mnémo",
                     "symbole", "code"}
_NAME_COL_NAMES = {"company", "societe", "société", "name", "company name"}


def _norm_header(col) -> str:
    text = str(col).strip().lower()
    text = re.sub(r"\[.*?\]", "", text)          # notes Wikipedia [35]
    text = re.sub(r"[^a-zà-ÿ0-9 ]", "", text)
    return text.strip()


def _clean_ticker(value: str) -> str:
    text = str(value).strip().upper()
    text = re.sub(r"\[.*?\]", "", text)          # notes Wikipedia
    text = text.split()[0] if text.split() else ""
    return re.sub(r"[^A-Z0-9.\-]", "", text)


def _wiki_tables(url: str) -> list[pd.DataFrame]:
    """Tables d'une page Wikipedia : read_html d'abord, scraping en secours."""
    try:
        return pd.read_html(url, storage_options=HEADERS)
    except Exception:
        pass
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        return pd.read_html(resp.text)
    except Exception:
        return []


def _extract_from_wiki(pages: list[str], default_suffix: str,
                       min_rows: int = 20) -> list[tuple[str, str]]:
    """Extrait les (ticker, société) des tableaux des pages données."""
    found: dict[str, str] = {}
    for url in pages:
        try:
            tables = _wiki_tables(url)
        except Exception:
            continue
        for table in tables:
            if table.shape[0] < min_rows:
                continue
            norm_cols = {_norm_header(c): c for c in table.columns}
            ticker_col = next(
                (norm_cols[c] for c in norm_cols if c in _TICKER_COL_NAMES),
                None,
            )
            if ticker_col is None:
                continue
            name_col = next(
                (norm_cols[c] for c in norm_cols if c in _NAME_COL_NAMES),
                None,
            )
            for _, row in table.iterrows():
                ticker = _clean_ticker(row[ticker_col])
                if not ticker or "." not in ticker and not ticker.isalpha():
                    continue
                if "." not in ticker:
                    ticker = ticker + default_suffix
                if name_col is not None:
                    name = str(row[name_col]).strip()
                else:
                    name = ticker
                if ticker and ticker not in found:
                    found[ticker] = name
            if found:
                break
        if len(found) >= min_rows:
            break
    return sorted(found.items())


# ---------------------------------------------------------------------------
# Univers US (Finviz)
# ---------------------------------------------------------------------------

def _screen_with_finvizfinance(filters: dict[str, str]) -> pd.DataFrame:
    from finvizfinance.screener.overview import Overview

    overview = Overview()
    overview.set_filter(filters_dict=filters)
    df = overview.screener_view(order="Market Cap.", verbose=0)
    return df if df is not None else pd.DataFrame()


def _screen_with_requests(filters: dict[str, str]) -> pd.DataFrame:
    f_param = ",".join(FILTER_CODES[(k, v)] for k, v in filters.items())
    url = f"https://finviz.com/screener.ashx?v=111&f={f_param}"
    rows: list[dict] = []
    page = 1
    with requests.Session() as session:
        session.headers.update(HEADERS)
        while page <= 5:
            resp = session.get(url, params={"r": page} if page > 1 else {},
                               timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            table = (
                soup.find("table", class_="styled-table-full")
                or soup.find("table", id="screener-0")
            )
            if table is None:
                break
            headers = [th.get_text(strip=True) for th in table.find_all("th")]
            added = 0
            for tr in table.find_all("tr")[1:]:
                cells = [td.get_text(strip=True) for td in tr.find_all("td")]
                if not cells or len(cells) != len(headers):
                    continue
                rows.append(dict(zip(headers, cells)))
                added += 1
            if added == 0 or len(rows) >= MAX_US_TICKERS:
                break
            page += 25
            time.sleep(0.3)
    return pd.DataFrame(rows)


def _parse_num(text) -> float | None:
    if text is None:
        return None
    raw = str(text).strip().replace(",", "")
    if raw in {"", "-", "—"}:
        return None
    multipliers = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
    try:
        if raw and raw[-1].upper() in multipliers:
            return float(raw[:-1]) * multipliers[raw[-1].upper()]
        return float(raw)
    except ValueError:
        return None


def load_us_finviz(min_market_cap: float = 2_000_000_000.0,
                   max_tickers: int = MAX_US_TICKERS) -> pd.DataFrame:
    """Pré-filtrage Finviz : cap > seuil, P/E < 20, P/B < 2.5, CR > 1.3.

    Les seuils fins (P/B 2.5, CR 1.3) sont appliqués en post-filtre numérique :
    les cases Finviz les plus proches (« Under 3 », « Over 1 ») sont utilisées
    côté screener pour rester gratuit et rapide.
    """
    bucket = next(value for threshold, value in FINVIZ_CAP_BUCKETS
                  if min_market_cap >= threshold)
    filters = {
        "Market Cap.": bucket,
        "P/E": "Under 20",
        "P/B": "Under 3",
        "Current Ratio": "Over 1",
    }

    errors: list[str] = []
    df = pd.DataFrame()
    try:
        df = _screen_with_finvizfinance(filters)
    except Exception as exc:  # noqa: BLE001 — Finviz change souvent de HTML
        errors.append(f"finvizfinance : {exc}")
    if df.empty:
        try:
            df = _screen_with_requests(filters)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"scraping requests : {exc}")
    if df.empty:
        raise RuntimeError(
            "Screener Finviz indisponible. Détails : " + " | ".join(errors)
        )

    rename = {}
    for col in df.columns:
        low = str(col).strip().lower().rstrip(".")
        if low in {"ticker", "symbol"}:
            rename[col] = "Ticker"
        elif low in {"company", "company name"}:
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
        elif low == "current ratio":
            rename[col] = "Current Ratio"
    df = df.rename(columns=rename)

    if "P/B" in df.columns:
        df = df[df["P/B"].map(_parse_num).map(
            lambda v: v is None or v < 2.5)]
    if "Current Ratio" in df.columns:
        df = df[df["Current Ratio"].map(_parse_num).map(
            lambda v: v is None or v > 1.3)]

    keep = [c for c in ["Ticker", "Company", "Sector", "Industry", "Country",
                        "Price", "Market Cap", "P/E", "P/B", "Current Ratio"]
            if c in df.columns]
    df = df[keep].copy()
    df["Ticker"] = df["Ticker"].astype(str).str.strip()
    df = df.drop_duplicates(subset="Ticker")
    return df.head(max_tickers).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Univers Europe (Wikipedia + secours)
# ---------------------------------------------------------------------------

def load_europe() -> pd.DataFrame:
    """Tickers SBF 120 (via Wikipedia Paris) + DAX (via Wikipedia DAX).

    Liste de secours codée en dur si le scraping ne renvoie pas assez de
    valeurs. Colonnes : Ticker, Company, Country.
    """
    rows: dict[str, dict] = {}
    try:
        for ticker, name in _extract_from_wiki(WIKI_FR_PAGES, ".PA"):
            rows[ticker] = {"Ticker": ticker, "Company": name,
                            "Country": "France"}
        for ticker, name in _extract_from_wiki(WIKI_DE_PAGES, ".DE"):
            rows.setdefault(ticker, {"Ticker": ticker, "Company": name,
                                     "Country": "Germany"})
    except Exception:
        rows = {}
    if len(rows) < 60:
        rows = {t: {"Ticker": t, "Company": t, "Country": "France/Allemagne"}
                for t in EUROPE_FALLBACK_TICKERS}
    df = pd.DataFrame(list(rows.values()))
    return df.sort_values("Ticker").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Liste personnalisée
# ---------------------------------------------------------------------------

def load_custom(raw: str) -> pd.DataFrame:
    """Tickers séparés par virgules, espaces ou sauts de ligne."""
    tokens = re.split(r"[,\n;]+", raw or "")
    tickers = [t.strip().upper() for t in tokens if t.strip()]
    seen: dict[str, dict] = {}
    for t in tickers:
        seen.setdefault(t, {"Ticker": t, "Company": t, "Country": ""})
    return pd.DataFrame(list(seen.values()))


# ---------------------------------------------------------------------------
# API unifiée
# ---------------------------------------------------------------------------

def load_universe(source: str, custom_raw: str = "",
                  min_market_cap: float = 2_000_000_000.0) -> pd.DataFrame:
    """Retourne un DataFrame [Ticker, Company, Country, ...] selon la source."""
    if source == UNIVERSE_US:
        return load_us_finviz(min_market_cap=min_market_cap)
    if source == UNIVERSE_EUROPE:
        return load_europe()
    if source == UNIVERSE_CUSTOM:
        df = load_custom(custom_raw)
        if df.empty:
            raise ValueError(
                "Liste personnalisée vide : collez des tickers séparés par "
                "des virgules (ex. PBH, GNTX, DG.PA, VIE.PA)."
            )
        return df
    raise ValueError(f"Univers inconnu : {source}")
