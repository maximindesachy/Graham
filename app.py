"""Station d'analyse fondamentale institutionnelle v3 — Graham + Qualité.

Onglet 1 : Screener & Opportunités (score synthétique, badges, export CSV).
Onglet 2 : Tear Sheet Plotly (CA/marge, FCF vs résultat net, actions en
circulation, trésorerie vs dette) + grille d'audit Graham & Piotroski.

Lancement :
    streamlit run app.py
"""

from __future__ import annotations

import statistics

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import graham_analyzer as ga
import quality_metrics as qm
import universe_loader as ul
from graham_analyzer import GrahamParams
from quality_metrics import QualityReport

st.set_page_config(page_title="Graham Value Screener v3 (CTO)", page_icon="📊",
                   layout="wide")

# ---------------------------------------------------------------------------
# Cache : aucune requête réseau n'est relancée en bougeant un curseur.
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner="Pré-filtrage Finviz…")
def cached_us_universe(min_market_cap: float) -> pd.DataFrame:
    return ul.load_us_finviz(min_market_cap=min_market_cap)


@st.cache_data(ttl=3600, show_spinner="Chargement SBF 120 / DAX (Wikipedia)…")
def cached_europe_universe() -> pd.DataFrame:
    return ul.load_europe()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_snapshot(ticker: str) -> dict | None:
    return ga.fetch_ticker_snapshot(ticker)


# ---------------------------------------------------------------------------
# Profils
# ---------------------------------------------------------------------------

PROFILES = {
    "Défensif": {
        "min_market_cap": 2_000_000_000.0,
        "max_per3": 15.0,
        "max_pb": 1.5,
        "min_graham_score": 5,
        "min_f_score": 6,
    },
    "Entreprenant": {
        "min_market_cap": 300_000_000.0,
        "max_per3": 15.0,
        "max_pb": 1.5,
        "min_graham_score": 4,
        "min_f_score": 5,
    },
    "Quality-Value Hybride": {
        "min_market_cap": 1_000_000_000.0,
        "max_per3": 18.0,
        "max_pb": 2.0,
        "min_graham_score": 5,
        "min_f_score": 7,
    },
}


def synthetic_score(margin: float | None, graham_score: int,
                    f_score: int) -> float | None:
    """Score synthétique /100 : 40 % marge de sécurité (plafonnée à 50 %),
    30 % score Graham (/7), 30 % Piotroski (/9)."""
    if margin is None:
        return None
    margin_part = min(max(margin, -50.0), 50.0) / 50.0
    return round(100.0 * (0.4 * margin_part + 0.3 * graham_score / 7.0
                          + 0.3 * f_score / 9.0), 1)


def badges_for(report: ga.GrahamReport, quality: QualityReport) -> str:
    badges = []
    if report.value_modern:
        badges.append("💎 Value Moderne")
    if report.buybacks:
        badges.append("🔁 Rachats")
    if quality.is_high_cyclic_risk:
        badges.append("⚠️ Cyclique")
    return " · ".join(badges)


def check_points(report: ga.GrahamReport, quality: QualityReport) -> list[str]:
    """3 à 4 points de vérification / alertes spécifiques avant achat."""
    points: list[str] = []
    cur = report.currency or "USD"

    total_debt = (max(report.total_debt_history.values())
                  if report.total_debt_history else None)
    assets = report.total_assets
    if total_debt is not None and assets:
        leverage = total_debt / assets
        if leverage > 0.5:
            points.append(f"⚠️ **Endettement élevé** : dette totale "
                          f"{total_debt / 1e9:.2f} Md{cur}, soit "
                          f"{leverage * 100:.0f} % de l'actif total.")
        elif report.long_term_debt is not None and report.working_capital is not None \
                and report.long_term_debt <= report.working_capital:
            points.append(f"✅ **Bilan solide** : dette LT couverte par le "
                          f"fonds de roulement ({report.working_capital / 1e9:.2f} "
                          f"Md{cur}).")
    elif report.long_term_debt is None:
        points.append("⚠️ **Données de dette indisponibles** : vérifier le "
                      "bilan sur le document annuel avant tout achat.")

    if quality.cyclic_risk == "Élevé":
        points.append(f"⚠️ **Risque cyclique élevé** : {quality.cyclic_reason}")
    elif quality.cyclic_risk == "Faible":
        points.append("✅ **Profil peu cyclique** : marges opérationnelles "
                      "stables sur les derniers exercices.")

    mos = report.margin_of_safety
    if mos is not None:
        if mos >= 30:
            points.append(f"✅ **Décote profonde** : {mos:.0f} % sous la "
                          "valeur de Graham — coussin de sécurité important.")
        elif mos < 0:
            points.append(f"⚠️ **Surcote** : le cours dépasse la valeur de "
                          f"Graham de {abs(mos):.0f} % — décote sur actif "
                          "net absente.")

    fy = report.fcf_yield
    if fy is not None:
        if fy >= 4:
            points.append(f"✅ **Rendement FCF attractif** : {fy:.1f} % de la "
                          "capitalisation (conversion du résultat en cash).")
        elif fy < 1.5:
            points.append(f"⚠️ **Rendement FCF faible** : {fy:.1f} % — "
                          "vérifier la conversion du bénéfice en cash.")

    if quality.f_score >= 8:
        points.append(f"✅ **Qualité comptable remarquable** : Piotroski "
                      f"F-Score {quality.f_score}/9.")
    elif quality.f_score <= 4 and quality.f_score_computable:
        points.append(f"⚠️ **Qualité comptable fragile** : Piotroski F-Score "
                      f"{quality.f_score}/9 — analyse des accruals conseillée.")

    if report.buybacks:
        points.append("🔁 **Efficience CTO** : rachats d'actions nets sur 3 "
                      "exercices — non fiscalisés au PFU tant qu'aucune "
                      "vente n'intervient.")
    if report.value_modern:
        points.append("💎 **Value moderne** : immatériels chers au bilan "
                      "mais génération de cash-flow (EV/FCF) et ROIC élevés.")

    return points[:4] if len(points) >= 3 else points + [
        "ℹ️ Compléter l'analyse par la lecture du document annuel "
        "(dette hors bilan, litiges, concentration client)."
    ]


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

def main() -> None:
    st.markdown(
        """
        # 🏛️ Graham Value Screener v3 — station d'analyse fondamentale
        **Value (Graham) × Qualité (Piotroski, ROIC, marges)** sur les marchés
        américain et européen, pensée pour un Compte-Titres Ordinaire français.
        """
    )

    # -----------------------------------------------------------------------
    # Barre latérale
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Paramètres du scan")

        source = st.selectbox("Univers", [ul.UNIVERSE_US, ul.UNIVERSE_EUROPE,
                                          ul.UNIVERSE_CUSTOM])
        custom_raw = ""
        if source == ul.UNIVERSE_CUSTOM:
            custom_raw = st.text_area(
                "Tickers personnalisés (séparés par des virgules)",
                value="PBH, GNTX, DG.PA, VIE.PA", height=90,
            )

        profile_name = st.selectbox("Profil d'investisseur", list(PROFILES.keys()))
        defaults = PROFILES[profile_name]

        min_cap_b = st.slider(
            "Capitalisation minimale (Md$, univers US)",
            min_value=0.05, max_value=50.0,
            value=defaults["min_market_cap"] / 1e9, step=0.05, format="%.2f",
        )
        min_margin = st.slider(
            "Marge de sécurité minimale (%)", min_value=-50.0, max_value=100.0,
            value=0.0, step=1.0,
        )
        min_graham_score = st.slider(
            "Score Graham minimal (/7)", min_value=0, max_value=7,
            value=int(defaults["min_graham_score"]), step=1,
        )
        min_f_score = st.slider(
            "Piotroski F-Score minimal (/9)", min_value=0, max_value=9,
            value=int(defaults["min_f_score"]), step=1,
        )
        hide_cyclical = st.checkbox(
            "Masquer les valeurs à risque cyclique élevé", value=False,
        )
        st.caption(
            f"Seuils Graham du profil : PER₃ ≤ {defaults['max_per3']:.0f}, "
            f"P/B ≤ {defaults['max_pb']:.1f}. Cache 1 h : les curseurs ne "
            "relancent pas les téléchargements."
        )

        scan_clicked = st.button("🚀 Lancer le scan", type="primary",
                                 use_container_width=True)

    params = GrahamParams(
        min_market_cap=min_cap_b * 1e9,
        max_per3=float(defaults["max_per3"]),
        max_pb=float(defaults["max_pb"]),
    )

    # -----------------------------------------------------------------------
    # Scan
    # -----------------------------------------------------------------------
    if scan_clicked:
        try:
            if source == ul.UNIVERSE_US:
                universe = cached_us_universe(min_cap_b * 1e9)
            elif source == ul.UNIVERSE_EUROPE:
                universe = cached_europe_universe()
            else:
                universe = ul.load_custom(custom_raw)
                if universe.empty:
                    raise ValueError("Liste personnalisée vide : collez des "
                                     "tickers séparés par des virgules.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Chargement de l'univers impossible : {exc}")
            return

        tickers = universe["Ticker"].tolist()
        st.success(f"Univers : {len(tickers)} titres ({source}).")

        progress = st.progress(0.0, text="Téléchargement des bilans…")
        reports: list[ga.GrahamReport] = []
        qualities: dict[str, QualityReport] = {}

        for done, ticker in enumerate(tickers, start=1):
            progress.progress(
                done / len(tickers),
                text=f"Audit {ticker} ({done}/{len(tickers)})…",
            )
            snapshot = cached_snapshot(ticker)
            quality = qm.analyze_quality(snapshot or {})
            qualities[ticker.upper()] = quality
            try:
                report = ga.analyze_snapshot(snapshot or {}, params,
                                             quality=quality)
            except Exception as exc:  # noqa: BLE001
                report = ga.GrahamReport(ticker=ticker.upper(), error=str(exc))
            reports.append(report)
            if done < len(tickers):
                import time
                time.sleep(0.2)

        reports = ga.deduplicate_reports(reports)
        progress.progress(1.0, text="Scan terminé.")
        st.session_state["results"] = [
            (r, qualities.get(r.ticker, QualityReport())) for r in reports
        ]
        st.rerun()

    results = st.session_state.get("results")
    if not results:
        st.info("Choisissez un univers et lancez le scan depuis la barre "
                "latérale.")
        return

    tab1, tab2 = st.tabs(["🎯 Screener & Opportunités",
                          "🔬 Tear Sheet (analyse approfondie)"])

    # =====================================================================
    # Onglet 1 — Screener
    # =====================================================================
    with tab1:
        evaluable = [(r, q) for r, q in results
                     if not r.excluded and not r.error]
        excluded_fin = sum(1 for r, _ in results if r.excluded)
        errored = sum(1 for r, _ in results if r.error)

        retained = [
            (r, q) for r, q in evaluable
            if r.margin_of_safety is not None
            and r.margin_of_safety >= min_margin
            and r.score >= min_graham_score
            and q.f_score >= min_f_score
            and not (hide_cyclical and q.is_high_cyclic_risk)
        ]
        retained.sort(
            key=lambda rq: (synthetic_score(rq[0].margin_of_safety,
                                            rq[0].score, rq[1].f_score) or -999),
            reverse=True,
        )

        margins_retained = [r.margin_of_safety for r, _ in retained
                            if r.margin_of_safety is not None]
        fscores = [q.f_score for _, q in evaluable if q.f_score_computable]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Titres analysés", len(results))
        k2.metric("Cibles retenues", len(retained))
        k3.metric("Marge de sécurité médiane",
                  f"{statistics.median(margins_retained):.1f} %"
                  if margins_retained else "n/d")
        k4.metric("Piotroski moyen",
                  f"{statistics.fmean(fscores):.1f}/9" if fscores else "n/d")
        k5.metric("Exclues / indisponibles", f"{excluded_fin} / {errored}")

        st.subheader("Cibles triées par score synthétique")

        rows = []
        for r, q in retained:
            rows.append({
                "Ticker": r.ticker,
                "Nom": r.name,
                "Prix": r.price,
                "Dev.": r.currency,
                "Valeur Graham": round(r.graham_number, 2)
                if r.graham_number else None,
                "Marge sécu. (%)": round(r.margin_of_safety, 1)
                if r.margin_of_safety is not None else None,
                "PER 3 ans": round(r.per_3y, 1) if r.per_3y is not None else None,
                "P/B": round(r.pb, 2) if r.pb is not None else None,
                "EV/FCF": round(r.ev_fcf, 1) if r.ev_fcf is not None else None,
                "ROIC 3 ans (%)": round(q.roic_3y, 1)
                if q.roic_3y is not None else None,
                "Piotroski (/9)": q.f_score,
                "Graham (/7)": f"{r.score}/7",
                "Score synth.": synthetic_score(r.margin_of_safety, r.score,
                                               q.f_score),
                "Badges": badges_for(r, q),
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True,
                         height=min(35 * (len(rows) + 1), 560))
        else:
            st.warning("Aucune cible ne passe les filtres actuels. Élargissez "
                       "la marge de sécurité minimale ou baissez les scores "
                       "minimaux.")

        export_cols = ["Ticker", "Nom", "Prix", "Dev.", "Valeur Graham",
                       "Marge sécu. (%)", "PER 3 ans", "P/B", "EV/FCF",
                       "ROIC 3 ans (%)", "Piotroski (/9)", "Graham (/7)",
                       "Score synth.", "Badges"]
        watchlist = pd.DataFrame(rows).reindex(columns=export_cols) if rows \
            else pd.DataFrame(columns=export_cols)
        st.download_button(
            "⬇️ Exporter la watchlist en CSV",
            data=watchlist.to_csv(index=False).encode("utf-8"),
            file_name="watchlist_graham_v3.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if evaluable:
            all_rows = []
            for r, q in sorted(evaluable, key=lambda rq: rq[0].ticker):
                all_rows.append({
                    "Ticker": r.ticker, "Nom": r.name, "Prix": r.price,
                    "Dev.": r.currency,
                    "Valeur Graham": round(r.graham_number, 2)
                    if r.graham_number else None,
                    "Marge sécu. (%)": round(r.margin_of_safety, 1)
                    if r.margin_of_safety is not None else None,
                    "PER 3 ans": round(r.per_3y, 1)
                    if r.per_3y is not None else None,
                    "P/B": round(r.pb, 2) if r.pb is not None else None,
                    "EV/FCF": round(r.ev_fcf, 1)
                    if r.ev_fcf is not None else None,
                    "ROIC 3 ans (%)": round(q.roic_3y, 1)
                    if q.roic_3y is not None else None,
                    "Piotroski (/9)": q.f_score,
                    "Graham (/7)": f"{r.score}/7",
                    "Score synth.": synthetic_score(r.margin_of_safety,
                                                    r.score, q.f_score),
                    "Badges": badges_for(r, q),
                })
            st.caption(f"Titres évaluables hors filtres : {len(all_rows)} "
                       "(disponibles dans l'export ci-dessus pour le scan "
                       "retenu uniquement).")

    # =====================================================================
    # Onglet 2 — Tear Sheet
    # =====================================================================
    with tab2:
        evaluable_sorted = sorted(evaluable, key=lambda rq: rq[0].ticker)
        if not evaluable_sorted:
            st.warning("Aucune donnée exploitable dans ce scan.")
            return

        labels = [f"{r.ticker} — {r.name} (Graham {r.score}/7, "
                  f"Piotroski {q.f_score}/9)"
                  for r, q in evaluable_sorted]
        choice = st.selectbox("Titre à analyser", labels, index=0)
        report, quality = evaluable_sorted[labels.index(choice)]
        cur = report.currency or "USD"

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Prix", f"{report.price:.2f} {cur}" if report.price else "n/d")
        d2.metric("Valeur Graham",
                  f"{report.graham_number:.2f}" if report.graham_number else "n/d")
        d3.metric("Marge de sécurité",
                  f"{report.margin_of_safety:.1f} %"
                  if report.margin_of_safety is not None else "n/d")
        d4.metric("ROIC moyen 3 ans",
                  f"{quality.roic_3y:.1f} %" if quality.roic_3y is not None
                  else "n/d")
        d5.metric("Piotroski F-Score",
                  f"{quality.f_score}/9" if quality.f_score_computable else "n/d")

        if report.fx_note:
            st.caption(f"💱 Conversion appliquée : {report.fx_note} — bilans "
                       f"en {report.financial_currency}, cotation en "
                       f"{report.currency}.")

        st.subheader("Tear sheet — 4 derniers exercices")

        def hist_frame(history: dict) -> pd.Series:
            return pd.Series(history, dtype=float).sort_index()

        def empty_fig(title: str) -> go.Figure:
            fig = go.Figure()
            fig.update_layout(title=title, height=340,
                              margin=dict(l=10, r=10, t=50, b=10))
            return fig

        years = sorted(set(report.revenue_history)
                       | set(report.operating_income_history))
        if years:
            rev = hist_frame(report.revenue_history)
            op = hist_frame(report.operating_income_history)
            margin_pct = (op / rev * 100.0).dropna()
            fig1 = go.Figure()
            fig1.add_bar(x=rev.index, y=rev.values, name="Chiffre d'affaires")
            fig1.add_bar(x=op.index, y=op.values, name="Résultat opérationnel")
            if not margin_pct.empty:
                fig1.add_scatter(x=margin_pct.index, y=margin_pct.values,
                                 name="Marge op. (%)", yaxis="y2",
                                 mode="lines+markers")
            fig1.update_layout(
                barmode="group", height=340,
                margin=dict(l=10, r=10, t=50, b=10),
                yaxis2=dict(overlaying="y", side="right", title="Marge (%)"),
                legend=dict(orientation="h", y=-0.15),
            )
        else:
            fig1 = empty_fig("Chiffre d'affaires & résultat opérationnel")
        fig1.update_layout(title="CA & résultat opérationnel (+ marge %)")

        if report.fcf_history or report.net_income_history:
            fcf = hist_frame(report.fcf_history)
            ni = hist_frame(report.net_income_history)
            fig2 = go.Figure()
            fig2.add_bar(x=fcf.index, y=fcf.values, name="Free Cash-Flow")
            fig2.add_bar(x=ni.index, y=ni.values, name="Bénéfice net")
            fig2.update_layout(
                barmode="group", height=340,
                margin=dict(l=10, r=10, t=50, b=10),
                legend=dict(orientation="h", y=-0.15),
                title="FCF vs bénéfice net (conversion en cash)",
            )
        else:
            fig2 = empty_fig("FCF vs bénéfice net")

        if report.shares_history:
            sh = hist_frame(report.shares_history)
            fig3 = go.Figure()
            fig3.add_scatter(x=sh.index, y=sh.values, name="Actions",
                             mode="lines+markers", fill="tozeroy")
            fig3.update_layout(
                height=340, margin=dict(l=10, r=10, t=50, b=10),
                title="Actions en circulation (rachats / dilution)",
            )
        else:
            fig3 = empty_fig("Actions en circulation")

        if report.cash_history or report.total_debt_history:
            cash = hist_frame(report.cash_history)
            debt = hist_frame(report.total_debt_history)
            fig4 = go.Figure()
            fig4.add_bar(x=cash.index, y=cash.values, name="Trésorerie")
            fig4.add_bar(x=debt.index, y=debt.values, name="Dette totale")
            fig4.update_layout(
                barmode="group", height=340,
                margin=dict(l=10, r=10, t=50, b=10),
                legend=dict(orientation="h", y=-0.15),
                title="Trésorerie vs dette totale",
            )
        else:
            fig4 = empty_fig("Trésorerie vs dette totale")

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(fig1, use_container_width=True)
        with col_b:
            st.plotly_chart(fig2, use_container_width=True)
        col_c, col_d = st.columns(2)
        with col_c:
            st.plotly_chart(fig3, use_container_width=True)
        with col_d:
            st.plotly_chart(fig4, use_container_width=True)

        # --- Grille d'audit -------------------------------------------------
        st.subheader("Grille d'audit")
        g1, g2 = st.columns(2)

        with g1:
            st.markdown("**Les 7 règles de Benjamin Graham**")
            graham_rows = [{
                "Règle": c.label,
                "Statut": "✅" if c.passed else "❌",
                "Valeur": c.detail,
            } for c in report.criteria]
            st.dataframe(pd.DataFrame(graham_rows), use_container_width=True,
                         hide_index=True)

        with g2:
            st.markdown("**Piotroski F-Score (/9)**")
            if quality.f_score_points:
                pio_rows = [{
                    "Point": f"{p.number}. {p.label}",
                    "Statut": "✅" if p.passed else "❌",
                    "Valeur": p.detail,
                } for p in quality.f_score_points]
                st.dataframe(pd.DataFrame(pio_rows), use_container_width=True,
                             hide_index=True)
            else:
                st.caption("Piotroski non calculable (bilan incomplet).")

            st.markdown("**Métriques de qualité**")
            cv_txt = f"{quality.margin_cv:.2f}" if quality.margin_cv is not None \
                else "n/d"
            q_rows = [{
                "Métrique": "ROIC moyen 3 ans",
                "Valeur": f"{quality.roic_3y:.1f} %"
                if quality.roic_3y is not None else "n/d",
            }, {
                "Métrique": "Volatilité de la marge op. (CV)",
                "Valeur": cv_txt,
            }, {
                "Métrique": "Risque cyclique",
                "Valeur": quality.cyclic_risk,
            }]
            st.dataframe(pd.DataFrame(q_rows), use_container_width=True,
                         hide_index=True)

        # --- Points de vérification avant achat ------------------------------
        st.subheader("Points de vérification avant achat")
        for point in check_points(report, quality):
            st.markdown(f"- {point}")

    st.caption(
        "Avertissement : outil pédagogique d'analyse fondamentale. Ne "
        "constitue pas un conseil en investissement. Données Yahoo Finance, "
        "Finviz et Wikipedia, susceptibles d'erreurs ou de retards."
    )


main()
