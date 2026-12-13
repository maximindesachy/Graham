"""
Filtre Qualité anti-value-trap.

Pour chaque titre audité, calcule :

- le **Piotroski F-Score** (/9) — rentabilité (ROA, OCF, accruals),
  levier/liquidité (dette, current ratio, émission d'actions) et
  efficience opérationnelle (marge brute, rotation des actifs) ;
- le **ROIC moyen sur 3 ans** : NOPAT / Capital investi, avec un taux
  d'imposition effectif borné entre 15 % et 30 % ;
- la **détection des cycliques** : coefficient de variation de la marge
  opérationnelle sur 3–4 ans, complété par une liste d'industries cycliques.

Toutes les fonctions prennent en entrée le même format de « snapshot » que
`graham_analyzer` : dictionnaires {ligne_comptable: {exercice: valeur}}.
Une donnée manquante n'annule pas le calcul : le point concerné est
simplement non validé (ou le métrique marqué indisponible).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

import pandas as pd

from graham_analyzer import find_row, to_float, _statement_frame

# Industries cycliques selon la classification GICS utilisée par Yahoo Finance.
CYCLIC_INDUSTRIES = {
    "marine shipping",
    "oil & gas",
    "oil & gas midstream",
    "oil & gas refining & marketing",
    "oil & gas e&p",
    "oil & gas integrated",
    "oil & gas equipment & services",
    "oil & gas drilling & exploration",
    "residential construction",
    "metals & mining",
    "steel",
    "auto manufacturers",
    "automobile manufacturers",
}

CV_CYCLIC_THRESHOLD = 0.30


@dataclass
class PiotroskiPoint:
    number: int
    label: str
    passed: bool
    detail: str


@dataclass
class QualityReport:
    f_score: int = 0
    f_score_points: list[PiotroskiPoint] = field(default_factory=list)
    f_score_computable: bool = False
    roic_3y: float | None = None            # en %, moyenne des exercices
    roic_history: dict = field(default_factory=dict)
    roic_computable: bool = False
    operating_margin_history: dict = field(default_factory=dict)
    margin_cv: float | None = None
    cyclic_risk: str = "n/d"                # "Faible" / "Élevé" / "n/d"
    cyclic_reason: str = ""

    @property
    def is_high_cyclic_risk(self) -> bool:
        return self.cyclic_risk == "Élevé"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _years_of(frame: pd.DataFrame | None) -> list[str]:
    """Exercices triés du plus récent au plus ancien."""
    if frame is None or frame.empty:
        return []
    return sorted((str(c) for c in frame.columns), reverse=True)


def _series(frame: pd.DataFrame | None, candidates: list[str]) -> dict:
    """Historique {exercice: valeur} d'une ligne comptable."""
    if frame is None or frame.empty:
        return {}
    row = find_row(frame, candidates)
    if row is None:
        return {}
    return {str(c): to_float(row[c]) for c in frame.columns
            if to_float(row[c]) is not None}


def _pair(history: dict) -> tuple[float | None, float | None]:
    """(N, N-1) d'un historique trié, None si l'exercice précédent manque."""
    values = [history[y] for y in sorted(history.keys(), reverse=True)]
    if len(values) >= 2:
        return values[0], values[1]
    return (values[0], None) if values else (None, None)


# ---------------------------------------------------------------------------
# Piotroski F-Score
# ---------------------------------------------------------------------------

def compute_piotroski(snapshot: dict) -> tuple[int, list[PiotroskiPoint], bool]:
    """Retourne (score /9, détail des 9 points, calculable)."""
    income = _statement_frame(snapshot, "income_stmt")
    balance = _statement_frame(snapshot, "balance_sheet")
    cashflow = _statement_frame(snapshot, "cashflow")

    assets_hist = _series(balance, ["Total Assets"])
    ni_hist = _series(income, ["Net Income"])
    ocf_hist = _series(cashflow, ["Operating Cash Flow"])
    ltd_hist = _series(balance, ["Long Term Debt And Capital Lease Obligation",
                                 "Long Term Debt Noncurrent", "Long Term Debt",
                                 "Total Debt"])
    ca_hist = _series(balance, ["Total Current Assets", "Current Assets"])
    cl_hist = _series(balance, ["Total Current Liabilities", "Current Liabilities"])
    shares_hist = _series(balance, ["Ordinary Shares Number",
                                    "Common Stock Shares Outstanding",
                                    "Share Issued"])
    gross_profit_hist = _series(income, ["Gross Profit"])
    revenue_hist = _series(income, ["Total Revenue", "Revenue"])

    points: list[PiotroskiPoint] = []

    def add(num: int, label: str, passed: bool | None, detail: str) -> None:
        points.append(PiotroskiPoint(num, label, bool(passed), detail))

    # --- Rentabilité ---------------------------------------------------------
    roa_n, roa_n1 = None, None
    if assets_hist and ni_hist:
        common = sorted(set(assets_hist) & set(ni_hist), reverse=True)
        if len(common) >= 1:
            roa_n = ni_hist[common[0]] / assets_hist[common[0]]
            if len(common) >= 2:
                roa_n1 = ni_hist[common[1]] / assets_hist[common[1]]
    add(1, "ROA > 0", roa_n is not None and roa_n > 0,
        f"ROA N-1 à N : {roa_n * 100:.1f} %" if roa_n is not None
        else "Actif total ou résultat net indisponible.")

    ocf_n, _ = _pair(ocf_hist)
    add(2, "Cash-flow d'exploitation > 0", ocf_n is not None and ocf_n > 0,
        f"OCF : {ocf_n / 1e9:.2f} Md" if ocf_n is not None
        else "OCF indisponible.")

    add(3, "ROA en hausse vs N-1",
        roa_n is not None and roa_n1 is not None and roa_n > roa_n1,
        f"ROA : {roa_n * 100:.1f} % vs {roa_n1 * 100:.1f} %"
        if roa_n is not None and roa_n1 is not None
        else "Deux exercices indisponibles.")

    ni_n, _ = _pair(ni_hist)
    add(4, "OCF > Résultat net (accruals)",
        ocf_n is not None and ni_n is not None and ocf_n > ni_n,
        f"OCF {ocf_n / 1e9:.2f} Md vs RN {ni_n / 1e9:.2f} Md"
        if ocf_n is not None and ni_n is not None
        else "OCF ou résultat net indisponible.")

    # --- Levier, liquidité, structure ----------------------------------------
    ltd_n, ltd_n1 = _pair(ltd_hist)
    ta_n, ta_n1 = _pair(assets_hist)
    lev_ok = None
    lev_detail = "Dette LT ou actif total indisponible."
    if ltd_n is not None and ta_n and ta_n > 0:
        if ltd_n1 is not None and ta_n1 and ta_n1 > 0:
            lev_n = ltd_n / ta_n
            lev_n1 = ltd_n1 / ta_n1
            lev_ok = lev_n <= lev_n1
            lev_detail = f"Dette LT/Actif : {lev_n * 100:.1f} % vs " \
                         f"{lev_n1 * 100:.1f} %"
        else:
            lev_ok = ltd_n / ta_n < 0.4
            lev_detail = f"Dette LT/Actif : {ltd_n / ta_n * 100:.1f} % " \
                         "(N-1 indisponible, seuil absolu 40 %)."
    add(5, "Levier (Dette LT / Actif) en baisse", lev_ok, lev_detail)

    cr_n = cr_n1 = None
    if ca_hist and cl_hist:
        common = sorted(set(ca_hist) & set(cl_hist), reverse=True)
        ratios = []
        for y in common:
            if cl_hist[y]:
                ratios.append(ca_hist[y] / cl_hist[y])
        if len(ratios) >= 1:
            cr_n = ratios[0]
        if len(ratios) >= 2:
            cr_n1 = ratios[1]
    add(6, "Current ratio en hausse vs N-1",
        cr_n is not None and cr_n1 is not None and cr_n > cr_n1,
        f"Current ratio : {cr_n:.2f} vs {cr_n1:.2f}"
        if cr_n is not None and cr_n1 is not None
        else "Actif/passif courant indisponible sur deux exercices.")

    sh_n, sh_n1 = _pair(shares_hist)
    add(7, "Aucune émission d'actions nouvelles",
        sh_n is not None and sh_n1 is not None and sh_n <= sh_n1 * 1.001,
        f"Actions : {sh_n / 1e6:.1f} M vs {sh_n1 / 1e6:.1f} M"
        if sh_n is not None and sh_n1 is not None
        else "Nombre d'actions indisponible sur deux exercices.")

    # --- Efficience opérationnelle -------------------------------------------
    gm_n = gm_n1 = None
    if gross_profit_hist and revenue_hist:
        common = sorted(set(gross_profit_hist) & set(revenue_hist),
                        reverse=True)
        margins = [gross_profit_hist[y] / revenue_hist[y]
                   for y in common if revenue_hist[y]]
        if len(margins) >= 1:
            gm_n = margins[0]
        if len(margins) >= 2:
            gm_n1 = margins[1]
    add(8, "Marge brute en hausse vs N-1",
        gm_n is not None and gm_n1 is not None and gm_n > gm_n1,
        f"Marge brute : {gm_n * 100:.1f} % vs {gm_n1 * 100:.1f} %"
        if gm_n is not None and gm_n1 is not None
        else "Marge brute indisponible (Gross Profit absent du compte de "
             "résultat).")

    at_n = at_n1 = None
    if revenue_hist and assets_hist:
        common = sorted(set(revenue_hist) & set(assets_hist), reverse=True)
        turns = [revenue_hist[y] / assets_hist[y] for y in common
                 if assets_hist[y]]
        if len(turns) >= 1:
            at_n = turns[0]
        if len(turns) >= 2:
            at_n1 = turns[1]
    add(9, "Rotation des actifs en hausse vs N-1",
        at_n is not None and at_n1 is not None and at_n > at_n1,
        f"CA/Actif : {at_n:.2f} vs {at_n1:.2f}"
        if at_n is not None and at_n1 is not None
        else "CA ou actif total indisponible sur deux exercices.")

    score = sum(1 for p in points if p.passed)
    computable = bool(assets_hist and ni_hist and ocf_hist)
    return score, points, computable


# ---------------------------------------------------------------------------
# ROIC
# ---------------------------------------------------------------------------

def compute_roic(snapshot: dict) -> tuple[float | None, dict, bool]:
    """ROIC moyen 3 ans en % : NOPAT / Capital investi.

    NOPAT = EBIT x (1 - taux d'imposition effectif), taux borné [15 %, 30 %].
    Capital investi = Total Equity + Total Debt - Cash.
    Retourne (roic_moyen_en_%, {exercice: roic_en_%}, calculable).
    """
    income = _statement_frame(snapshot, "income_stmt")
    balance = _statement_frame(snapshot, "balance_sheet")

    ebit_hist = _series(income, ["EBIT", "Operating Income"])
    pretax_hist = _series(income, ["Pretax Income", "Pre-Tax Income"])
    tax_hist = _series(income, ["Income Tax Expense", "Tax Provision",
                                "Income Tax Paid"])
    equity_hist = _series(balance, ["Stockholders Equity",
                                    "Total Stockholder Equity",
                                    "Total Equity Gross Minority Interest",
                                    "Common Stock Equity"])
    debt_hist = _series(balance, ["Total Debt", "Long Term Debt And Capital "
                                            "Lease Obligation",
                                  "Long Term Debt"])
    cash_hist = _series(balance, ["Cash And Cash Equivalents",
                                  "Cash Cash Equivalents And Short Term "
                                  "Investments"])

    history: dict[str, float] = {}
    for year in sorted(set(ebit_hist) & set(equity_hist), reverse=True)[:3]:
        ebit = ebit_hist[year]
        equity = equity_hist[year]
        if ebit is None or equity is None:
            continue
        pretax = pretax_hist.get(year)
        tax = tax_hist.get(year)
        if pretax and pretax > 0 and tax is not None:
            rate = min(0.30, max(0.15, tax / pretax))
        else:
            rate = 0.25
        nopat = ebit * (1.0 - rate)
        debt = debt_hist.get(year) or 0.0
        cash = cash_hist.get(year) or 0.0
        invested = equity + debt - cash
        if invested > 0:
            history[year] = nopat / invested * 100.0

    if not history:
        return None, {}, False
    return statistics.fmean(history.values()), history, True


# ---------------------------------------------------------------------------
# Détection des cycliques
# ---------------------------------------------------------------------------

def detect_cyclicality(snapshot: dict) -> tuple[str, str, float, dict]:
    """Retourne (niveau, raison, coefficient de variation, marge op. par an)."""
    income = _statement_frame(snapshot, "income_stmt")
    ebit_hist = _series(income, ["EBIT", "Operating Income"])
    revenue_hist = _series(income, ["Total Revenue", "Revenue"])
    industry = str(snapshot.get("industry") or "").strip()

    margins = {}
    for year in sorted(set(ebit_hist) & set(revenue_hist), reverse=True)[:4]:
        if revenue_hist[year]:
            margins[year] = ebit_hist[year] / revenue_hist[year] * 100.0

    if len(margins) < 3:
        reason = "Historique de marge opérationnelle insuffisant."
        level = "n/d"
        cv = None
    else:
        values = list(margins.values())
        mean = statistics.fmean(values)
        spread = statistics.pstdev(values)
        cv = abs(spread / mean) if mean else None
        if cv is not None and cv > CV_CYCLIC_THRESHOLD:
            level = "Élevé"
            reason = f"CV de la marge opérationnelle = {cv:.2f} (> 0.30)."
        elif industry.lower() in CYCLIC_INDUSTRIES:
            level = "Élevé"
            reason = f"Industrie cyclique ({industry})."
        else:
            level = "Faible"
            reason = f"CV de la marge opérationnelle = {cv:.2f} (<= 0.30) " \
                     f"et industrie non cyclique ({industry or 'n/d'})."

    if level != "Élevé" and industry.lower() in CYCLIC_INDUSTRIES:
        level = "Élevé"
        reason = f"Industrie cyclique ({industry})."
    return level, reason, cv, margins


# ---------------------------------------------------------------------------
# Entrée unique
# ---------------------------------------------------------------------------

def analyze_quality(snapshot: dict) -> QualityReport:
    """Calcule l'ensemble des métriques qualité d'un snapshot."""
    report = QualityReport()
    if not snapshot or snapshot.get("error"):
        return report

    score, points, computable = compute_piotroski(snapshot)
    report.f_score = score
    report.f_score_points = points
    report.f_score_computable = computable

    roic, roic_hist, roic_ok = compute_roic(snapshot)
    report.roic_3y = roic
    report.roic_history = roic_hist
    report.roic_computable = roic_ok

    level, reason, cv, margins = detect_cyclicality(snapshot)
    report.cyclic_risk = level
    report.cyclic_reason = reason
    report.margin_cv = cv
    report.operating_margin_history = margins
    return report
