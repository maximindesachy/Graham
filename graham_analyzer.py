"""
Étape 2 — Audit Graham approfondi à partir des états financiers `yfinance`.

Séparation volontaire en deux fonctions :

- `fetch_ticker_snapshot(ticker)` : appels réseau `yfinance`, retourne un dict
  Python simple (sérialisable / cachable par `st.cache_data`).
- `analyze_snapshot(snapshot, params)` : calculs comptables purs (aucun réseau),
  retourne un `GrahamReport` avec les 7 critères, le Nombre de Graham et la
  marge de sécurité.

Les clés comptables de `yfinance` variant selon les entreprises, toutes les
recherches de lignes passent par `find_row()` avec une liste de candidats.
Une donnée manquante ne fait jamais planter l'application : elle est marquée
comme indisponible et le critère concerné est simplement non validé.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict

import pandas as pd

FINANCIAL_SECTORS = {"Financial Services"}

# ---------------------------------------------------------------------------
# Utilitaires robustes de lecture des lignes comptables
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    return str(text).strip().lower()


def find_row(statement: pd.DataFrame | None, candidates: list[str]) -> pd.Series | None:
    """Retourne la première ligne de l'état financier dont le libellé normalisé
    contient l'un des mots-clés demandés (insensible à la casse)."""
    if statement is None or statement.empty:
        return None
    wanted = [_norm(c) for c in candidates]
    labels = {idx: _norm(idx) for idx in statement.index}
    for idx, label in labels.items():
        if label in wanted:
            return statement.loc[idx]
    for idx, label in labels.items():
        for w in wanted:
            if w in label:
                return statement.loc[idx]
    return None


def to_float(value) -> float | None:
    """Conversion numérique tolérante (gère NaN, None, '1.2B', '3%')."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    text = str(value).strip().replace(",", "").replace("%", "")
    multipliers = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
    if text and text[-1].lower() in multipliers and any(c.isdigit() for c in text):
        try:
            return float(text[:-1]) * multipliers[text[-1].lower()]
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def row_value(statement: pd.DataFrame | None, candidates: list[str],
              column=None) -> float | None:
    """Valeur numérique d'une ligne comptable (colonne la plus récente par défaut)."""
    row = find_row(statement, candidates)
    if row is None:
        return None
    if column is not None:
        if column not in row.index:
            return None
        return to_float(row[column])
    for col in row.index:
        v = to_float(row[col])
        if v is not None:
            return v
    return None


# ---------------------------------------------------------------------------
# Récupération réseau yfinance (à mettre en cache côté app)
# ---------------------------------------------------------------------------

def fetch_ticker_snapshot(ticker: str) -> dict | None:
    """Télécharge info + états financiers annuels d'un ticker.

    Retourne un dict JSON-compatible, ou None si le ticker est introuvable.
    Ne lève jamais d'exception : les erreurs réseau sont encodées dans le
    résultat (`"error": "..."`).
    """
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)

        info: dict = {}
        try:
            info = t.info or {}
        except Exception:
            info = {}

        def safe_statement(getter) -> pd.DataFrame | None:
            try:
                df = getter()
                if df is None or not isinstance(df, pd.DataFrame) or df.empty:
                    return None
                return df
            except Exception:
                return None

        income = safe_statement(lambda: t.income_stmt)
        balance = safe_statement(lambda: t.balance_sheet)
        cashflow = safe_statement(lambda: t.cashflow)

        if income is None and balance is None and cashflow is None and not info:
            return None

        def df_to_dict(df: pd.DataFrame | None) -> dict:
            if df is None or df.empty:
                return {}
            out: dict = {}
            for idx in df.index:
                series = df.loc[idx]
                out[str(idx)] = {
                    str(col): to_float(series[col]) for col in series.index
                }
            return out

        price = None
        for key in ("currentPrice", "regularMarketPrice", "previousClose"):
            price = to_float(info.get(key))
            if price is not None:
                break
        if price is None:
            try:
                price = to_float(t.fast_info.get("last_price"))
            except Exception:
                price = None

        return {
            "ticker": ticker.upper(),
            "price": price,
            "currency": info.get("currency") or "USD",
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "name": info.get("longName") or info.get("shortName") or ticker.upper(),
            "info": {
                "marketCap": to_float(info.get("marketCap")),
                "enterpriseValue": to_float(info.get("enterpriseValue")),
                "freeCashflow": to_float(info.get("freeCashflow")),
                "priceToBook": to_float(info.get("priceToBook")),
                "trailingEps": to_float(info.get("trailingEps")),
                "sharesOutstanding": to_float(info.get("sharesOutstanding")),
                "bookValue": to_float(info.get("bookValue")),
            },
            "income_stmt": df_to_dict(income),
            "balance_sheet": df_to_dict(balance),
            "cashflow": df_to_dict(cashflow),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — un ticker ne doit jamais casser le scan
        return {"ticker": ticker.upper(), "error": str(exc)}


# ---------------------------------------------------------------------------
# Paramètres et résultats
# ---------------------------------------------------------------------------

@dataclass
class GrahamParams:
    min_market_cap: float = 2_000_000_000.0   # Défensif ; Entreprenant : 300 M$
    max_current_ratio_target: float = 2.0     # seuil de liquidité générale
    max_per3: float = 15.0
    max_pb: float = 1.5
    max_pb_per3_product: float = 22.5
    max_ev_fcf: float = 15.0


@dataclass
class Criterion:
    key: str
    label: str
    passed: bool
    detail: str
    value: float | None = None


@dataclass
class GrahamReport:
    ticker: str
    name: str = ""
    sector: str = ""
    industry: str = ""
    price: float | None = None
    currency: str = "USD"
    excluded: bool = False
    exclusion_reason: str = ""
    error: str | None = None

    market_cap: float | None = None
    current_ratio: float | None = None
    working_capital: float | None = None
    long_term_debt: float | None = None
    eps_3y: float | None = None
    per_3y: float | None = None
    pb: float | None = None
    bvps: float | None = None
    ev: float | None = None
    fcf: float | None = None
    ev_fcf: float | None = None
    graham_number: float | None = None
    margin_of_safety: float | None = None
    buybacks: bool = False
    value_modern: bool = False
    positive_earnings_years: int = 0

    score: int = 0
    criteria: list[Criterion] = field(default_factory=list)
    revenue_history: dict = field(default_factory=dict)
    fcf_history: dict = field(default_factory=dict)
    net_income_history: dict = field(default_factory=dict)
    shares_history: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _statement_frame(snapshot: dict, key: str) -> pd.DataFrame | None:
    data = snapshot.get(key) or {}
    if not data:
        return None
    frame = pd.DataFrame.from_dict(data, orient="index")
    try:
        cols = sorted(frame.columns, key=lambda c: str(c), reverse=True)
        frame = frame[cols]
    except Exception:
        pass
    return frame


def analyze_snapshot(snapshot: dict, params: GrahamParams) -> GrahamReport:
    """Calcule les métriques et le score Graham à partir d'un snapshot caché."""
    ticker = snapshot.get("ticker", "?")
    report = GrahamReport(
        ticker=ticker,
        name=snapshot.get("name") or ticker,
        sector=snapshot.get("sector") or "",
        industry=snapshot.get("industry") or "",
        price=snapshot.get("price"),
        currency=snapshot.get("currency", "USD"),
        error=snapshot.get("error"),
    )

    if report.error or (report.price is None and not snapshot.get("info")):
        report.error = report.error or "Données indisponibles sur yfinance"
        return report

    if (report.sector or "").strip() in FINANCIAL_SECTORS:
        report.excluded = True
        report.exclusion_reason = (
            "Secteur Financial Services : ratio dette/fonds de roulement non pertinent "
            "(banques et assurances)."
        )
        return report

    income = _statement_frame(snapshot, "income_stmt")
    balance = _statement_frame(snapshot, "balance_sheet")
    cashflow = _statement_frame(snapshot, "cashflow")
    info = snapshot.get("info", {})
    price = report.price

    # --- Capitalisation -----------------------------------------------------
    shares = (
        row_value(balance, ["Ordinary Shares Number", "Common Stock Shares Outstanding",
                            "Share Issued"])
        or info.get("sharesOutstanding")
    )
    market_cap = info.get("marketCap")
    if market_cap is None and price is not None and shares:
        market_cap = price * shares
    report.market_cap = market_cap

    # --- Liquidité générale (critère 2) --------------------------------------
    current_assets = row_value(balance, ["Total Current Assets", "Current Assets",
                                         "Current Total Assets"])
    current_liabilities = row_value(balance, ["Total Current Liabilities", "Current Liabilities",
                                              "Current Total Liabilities"])
    if current_assets is not None and current_liabilities not in (None, 0.0):
        report.current_ratio = current_assets / current_liabilities
        report.working_capital = current_assets - current_liabilities

    # --- Dette à long terme (critère 3) --------------------------------------
    lt_debt = row_value(
        balance,
        [
            "Long Term Debt And Capital Lease Obligation",
            "Long Term Debt Noncurrent",
            "Long Term Debt",
            "Total Debt",
        ],
    )
    report.long_term_debt = lt_debt

    # --- Bénéfices / EPS (critères 4 et 5) -----------------------------------
    net_income_row = find_row(income, ["Net Income"])
    net_income_history: dict = {}
    if net_income_row is not None:
        for col in income.columns:
            v = to_float(net_income_row[col])
            if v is not None:
                net_income_history[str(col)] = v
    report.net_income_history = net_income_history

    ordered_years = list(net_income_history.keys())
    report.positive_earnings_years = sum(1 for v in net_income_history.values() if v > 0)

    eps_row = find_row(income, ["Diluted EPS", "Basic EPS"])
    eps_history: dict = {}
    if eps_row is not None:
        for col in income.columns:
            v = to_float(eps_row[col])
            if v is not None:
                eps_history[str(col)] = v
    if not eps_history and net_income_history and shares:
        eps_history = {
            year: ni / shares for year, ni in net_income_history.items() if ni is not None
        }
    eps_values = [v for _, v in sorted(eps_history.items(), reverse=True)[:3]]
    eps_values = [v for v in eps_values if v is not None]
    if eps_values:
        report.eps_3y = sum(eps_values) / len(eps_values)

    if report.eps_3y and report.eps_3y > 0 and price:
        report.per_3y = price / report.eps_3y

    # --- Book value, P/B (critère 6) ------------------------------------------
    equity = row_value(
        balance,
        ["Stockholders Equity", "Total Stockholder Equity",
         "Total Equity Gross Minority Interest", "Common Stock Equity"],
    )
    bvps = None
    if equity is not None and shares:
        bvps = equity / shares
    if (bvps is None or bvps <= 0) and info.get("bookValue"):
        bvps = info.get("bookValue")
    report.bvps = bvps

    pb = info.get("priceToBook")
    if (pb is None or pb <= 0) and bvps and price:
        pb = price / bvps
    report.pb = pb

    # --- Valeur de Graham et marge de sécurité --------------------------------
    if report.eps_3y and report.eps_3y > 0 and bvps and bvps > 0:
        report.graham_number = math.sqrt(22.5 * report.eps_3y * bvps)
        if price:
            report.margin_of_safety = (
                (report.graham_number - price) / report.graham_number * 100.0
            )

    # --- EV / FCF (adaptation CTO « Value moderne ») ---------------------------
    ev = info.get("enterpriseValue")
    if ev is None and market_cap is not None:
        total_debt = row_value(balance, ["Total Debt", "Long Term Debt And Capital Lease "
                                               "Obligation", "Long Term Debt"])
        cash = row_value(balance, ["Cash And Cash Equivalents", "Cash Cash Equivalents "
                                                       "And Short Term Investments"])
        ev = market_cap + (total_debt or 0.0) - (cash or 0.0)
    report.ev = ev

    fcf = row_value(cashflow, ["Free Cash Flow"])
    if fcf is None:
        ocf = row_value(cashflow, ["Operating Cash Flow"])
        capex = row_value(cashflow, ["Capital Expenditure"])
        if ocf is not None and capex is not None:
            fcf = ocf - abs(capex)
    report.fcf = fcf
    if ev is not None and fcf not in (None, 0.0) and fcf > 0:
        report.ev_fcf = ev / fcf

    # --- Rachats d'actions (adaptation CTO efficience fiscale) ------------------
    shares_row = find_row(balance, ["Ordinary Shares Number", "Common Stock Shares",
                                    "Share Issued"])
    if shares_row is not None:
        shares_history = {}
        for col in balance.columns:
            v = to_float(shares_row[col])
            if v is not None:
                shares_history[str(col)] = v
        report.shares_history = shares_history
        if len(shares_history) >= 2:
            ordered = [shares_history[y] for y in sorted(shares_history.keys())]
            report.buybacks = ordered[-1] < ordered[0] * 0.999
    if not report.buybacks and cashflow is not None:
        repurchase = row_value(cashflow, ["Repurchase Of Capital Stock",
                                          "Repurchase Of Common Stock"])
        report.buybacks = repurchase is not None and repurchase > 0

    # --- Historiques pour graphiques -------------------------------------------
    if income is not None:
        rev_row = find_row(income, ["Total Revenue", "Revenue"])
        if rev_row is not None:
            report.revenue_history = {
                str(col): to_float(rev_row[col])
                for col in income.columns
                if to_float(rev_row[col]) is not None
            }
    if cashflow is not None:
        fcf_row = find_row(cashflow, ["Free Cash Flow"])
        if fcf_row is None:
            ocf_row = find_row(cashflow, ["Operating Cash Flow"])
            capex_row = find_row(cashflow, ["Capital Expenditure"])
            if ocf_row is not None:
                report.fcf_history = {
                    str(col): (
                        (to_float(ocf_row[col]) or 0.0)
                        - abs(to_float(capex_row[col]) or 0.0)
                        if capex_row is not None
                        else to_float(ocf_row[col])
                    )
                    for col in cashflow.columns
                    if to_float(ocf_row[col]) is not None
                }
        else:
            report.fcf_history = {
                str(col): to_float(fcf_row[col])
                for col in cashflow.columns
                if to_float(fcf_row[col]) is not None
            }

    # ------------------------------------------------------------------
    # Évaluation des 7 critères
    # ------------------------------------------------------------------
    report.criteria = _evaluate_criteria(report, params, net_income_history)
    report.score = sum(1 for c in report.criteria if c.passed)

    report.value_modern = bool(
        report.pb is not None and report.pb > params.max_pb
        and report.ev_fcf is not None and report.ev_fcf <= params.max_ev_fcf
    )
    return report


def _evaluate_criteria(report: GrahamReport, params: GrahamParams,
                       net_income_history: dict) -> list[Criterion]:
    cur = report.currency or "USD"
    criteria: list[Criterion] = []

    # 1. Taille minimale
    if report.market_cap is None:
        criteria.append(Criterion("size", "1. Taille minimale", False,
                                  "Capitalisation indisponible."))
    else:
        ok = report.market_cap >= params.min_market_cap
        criteria.append(Criterion(
            "size", "1. Taille minimale", ok,
            f"Capitalisation {report.market_cap / 1e9:.2f} Md$ "
            f"(seuil {params.min_market_cap / 1e9:.2f} Md$).",
            report.market_cap,
        ))

    # 2. Liquidité générale
    if report.current_ratio is None:
        criteria.append(Criterion("liquidity", "2. Liquidité générale", False,
                                  "Actif/passif courant indisponible."))
    else:
        ok = report.current_ratio >= params.max_current_ratio_target
        criteria.append(Criterion(
            "liquidity", "2. Liquidité générale", ok,
            f"Current ratio {report.current_ratio:.2f} (seuil >= "
            f"{params.max_current_ratio_target:.1f}).",
            report.current_ratio,
        ))

    # 3. Solidité du bilan
    if report.long_term_debt is None or report.working_capital is None:
        criteria.append(Criterion("debt", "3. Solidité du bilan", False,
                                  "Dette LT ou fonds de roulement indisponible."))
    else:
        ok = report.long_term_debt <= report.working_capital
        criteria.append(Criterion(
            "debt", "3. Solidité du bilan", ok,
            f"Dette LT {report.long_term_debt / 1e9:.2f} Md$ vs Fonds de roulement "
            f"{report.working_capital / 1e9:.2f} Md$.",
            report.long_term_debt,
        ))

    # 4. Stabilité des bénéfices
    n_years = len(net_income_history)
    if n_years == 0:
        criteria.append(Criterion("stability", "4. Stabilité des bénéfices", False,
                                  "Bénéfice net indisponible."))
    else:
        ok = all(v > 0 for v in net_income_history.values())
        years_pos = report.positive_earnings_years
        criteria.append(Criterion(
            "stability", "4. Stabilité des bénéfices", ok,
            f"{years_pos}/{n_years} exercices bénéficiaires "
            f"({', '.join(sorted(net_income_history.keys(), reverse=True))}).",
        ))

    # 5. Valorisation sur bénéfices lissés
    if report.per_3y is None:
        criteria.append(Criterion("per3", "5. PER 3 ans", False,
                                  "BPA 3 ans indisponible ou négatif."))
    else:
        ok = report.per_3y <= params.max_per3
        criteria.append(Criterion(
            "per3", "5. Valorisation sur bénéfices lissés", ok,
            f"Prix / BPA_3ans = {report.per_3y:.1f} (seuil <= {params.max_per3:.0f}) — "
            f"BPA_3ans {report.eps_3y:.2f} {cur}.",
            report.per_3y,
        ))

    # 6. Valorisation sur actifs + produit Graham
    pb = report.pb
    if pb is None:
        criteria.append(Criterion("asset", "6. Valorisation sur actifs", False,
                                  "Price-to-Book indisponible."))
    else:
        pb_ok = pb <= params.max_pb
        product = (report.per_3y or 0.0) * pb
        product_ok = product <= params.max_pb_per3_product
        ok = pb_ok and product_ok
        criteria.append(Criterion(
            "asset", "6. Valorisation sur actifs", ok,
            f"P/B {pb:.2f} (seuil <= {params.max_pb:.1f}) ; PER_3ans x P/B = "
            f"{product:.1f} (seuil <= {params.max_pb_per3_product:.1f}).",
            pb,
        ))

    # 7. Adaptations CTO modernes
    ev_fcf_txt = f"{report.ev_fcf:.1f}" if report.ev_fcf is not None else "n/d"
    cto_ok = (report.ev_fcf is not None and report.ev_fcf <= params.max_ev_fcf) \
        or report.buybacks
    detail = f"EV/FCF {ev_fcf_txt} (seuil <= {params.max_ev_fcf:.0f}) ; " \
             f"rachats d'actions : {'Oui' if report.buybacks else 'Non'}."
    criteria.append(Criterion("cto", "7. Adaptations CTO (EV/FCF, buybacks)", cto_ok,
                              detail))
    return criteria


# ---------------------------------------------------------------------------
# Audit en masse (réseau, avec pause et callback de progression)
# ---------------------------------------------------------------------------

def audit_tickers(tickers: list[str], params: GrahamParams,
                  fetch_snapshot=None, progress_callback=None,
                  pause_seconds: float = 0.2) -> list[GrahamReport]:
    """Audit complet d'une liste de tickers.

    `fetch_snapshot` est injecté par l'application (version cachée par
    `st.cache_data`). `progress_callback(done, total, ticker)` est optionnel.
    """
    reports: list[GrahamReport] = []
    total = len(tickers)
    for done, ticker in enumerate(tickers, start=1):
        snapshot = fetch_snapshot(ticker) if fetch_snapshot else fetch_ticker_snapshot(ticker)
        try:
            report = analyze_snapshot(snapshot or {}, params)
        except Exception as exc:  # noqa: BLE001 — filet de sécurité ultime
            report = GrahamReport(ticker=ticker.upper(), error=str(exc))
        reports.append(report)
        if progress_callback:
            progress_callback(done, total, ticker)
        if done < total:
            time.sleep(pause_seconds)
    return reports
