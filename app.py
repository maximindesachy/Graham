"""Dashboard Streamlit — Stock picking « Value » selon Benjamin Graham.

Lancement :
    streamlit run app.py

Architecture :
    - screener_finviz.py  : étape 1, pré-filtrage des tickers (rapide).
    - graham_analyzer.py  : étape 2, audit comptable yfinance + scoring.
    - app.py              : interface, cache et mise en forme.
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

import graham_analyzer as ga
from graham_analyzer import GrahamParams
from screener_finviz import get_candidate_tickers, normalize_candidates

st.set_page_config(page_title="Graham Value Screener (CTO)", page_icon="📊",
                   layout="wide")

# ---------------------------------------------------------------------------
# Cache : déplacer un curseur ne relance JAMAIS les appels réseau.
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner="Interrogation du screener Finviz…")
def cached_candidates(profile: str) -> pd.DataFrame:
    df = get_candidate_tickers(profile)
    return normalize_candidates(df)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_snapshot(ticker: str) -> dict | None:
    return ga.fetch_ticker_snapshot(ticker)


# ---------------------------------------------------------------------------
# Profils et valeurs par défaut
# ---------------------------------------------------------------------------

PROFILES = {
    "Investisseur Défensif": {
        "min_market_cap": 2_000_000_000.0,
        "max_per3": 15.0,
        "max_pb": 1.5,
        "min_margin": 0.0,
        "finviz_profile": "defensif",
    },
    "Investisseur Entreprenant": {
        "min_market_cap": 300_000_000.0,
        "max_per3": 15.0,
        "max_pb": 1.5,
        "min_margin": 0.0,
        "finviz_profile": "entrepreneur",
    },
}


def rows_for_table(items: list[ga.GrahamReport]) -> list[dict]:
    rows = []
    for r in items:
        rows.append({
            "Ticker": r.ticker,
            "Nom": r.name,
            "Secteur": r.sector or "n/d",
            "Prix": r.price,
            "Devise": r.currency,
            "Valeur Graham": round(r.graham_number, 2)
            if r.graham_number is not None else None,
            "Marge de sécurité (%)": round(r.margin_of_safety, 1)
            if r.margin_of_safety is not None else None,
            "PER 3 ans": round(r.per_3y, 1) if r.per_3y is not None else None,
            "P/B": round(r.pb, 2) if r.pb is not None else None,
            "EV/FCF": round(r.ev_fcf, 1) if r.ev_fcf is not None else None,
            "Rachat d'actions": "Oui" if r.buybacks else "Non",
            "Score Graham (/7)": f"{r.score}/7",
            "Value moderne": "✅" if r.value_modern else "",
        })
    return rows


def main() -> None:
    st.markdown(
        """
        # 📊 Graham Value Screener — édition CTO
        Pré-filtrage **Finviz** (gratuit) puis audit **Benjamin Graham** sur les
        états financiers **yfinance** : 7 critères, Nombre de Graham, marge de
        sécurité et adaptations modernes pour un Compte-Titres Ordinaire.
        """
    )

    # -----------------------------------------------------------------------
    # Barre latérale
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Paramètres du scan")

        profile_name = st.selectbox("Profil d'investisseur", list(PROFILES.keys()))
        defaults = PROFILES[profile_name]

        min_cap_b = st.slider(
            "Capitalisation minimale (Md$)",
            min_value=0.05, max_value=50.0,
            value=defaults["min_market_cap"] / 1e9, step=0.05, format="%.2f",
        )
        max_per3 = st.slider(
            "PER 3 ans maximal", min_value=5.0, max_value=30.0,
            value=float(defaults["max_per3"]), step=0.5,
        )
        max_pb = st.slider(
            "Price-to-Book maximal", min_value=0.5, max_value=5.0,
            value=float(defaults["max_pb"]), step=0.1,
        )
        min_margin = st.slider(
            "Marge de sécurité minimale (%)", min_value=-50.0, max_value=100.0,
            value=float(defaults["min_margin"]), step=1.0,
        )

        scan_clicked = st.button("🚀 Lancer le scan du marché", type="primary",
                                 use_container_width=True)
        st.caption(
            "Données 100 % gratuites (Finviz + Yahoo Finance). Les résultats "
            "sont mis en cache 1 h : ajuster les curseurs ne relance pas le "
            "téléchargement."
        )

    params = GrahamParams(
        min_market_cap=min_cap_b * 1e9,
        max_per3=max_per3,
        max_pb=max_pb,
    )

    # -----------------------------------------------------------------------
    # Scan (étape 1 puis étape 2)
    # -----------------------------------------------------------------------
    if scan_clicked:
        try:
            with st.spinner("Étape 1/2 — Pré-filtrage Finviz…"):
                candidates = cached_candidates(
                    PROFILES[profile_name]["finviz_profile"]
                )
            tickers = candidates["Ticker"].tolist()
            st.success(f"Étape 1/2 : {len(tickers)} candidats pré-filtrés par "
                       f"Finviz (profil {profile_name}).")
        except Exception as exc:  # noqa: BLE001
            st.error(
                f"Étape 1/2 impossible : {exc}. Le screener Finviz est parfois "
                "limité en débit — réessayez dans quelques minutes."
            )
            return

        progress = st.progress(0.0, text="Étape 2/2 — Audit Graham yfinance…")

        def on_progress(done: int, total: int, ticker: str) -> None:
            progress.progress(done / max(total, 1),
                              text=f"Étape 2/2 — Audit {ticker} ({done}/{total})…")

        t0 = time.time()
        reports = ga.audit_tickers(
            tickers, params,
            fetch_snapshot=cached_snapshot,
            progress_callback=on_progress,
            pause_seconds=0.2,
        )
        progress.progress(1.0, text=f"Terminé en {time.time() - t0:.0f} s.")
        st.session_state["reports"] = reports
        st.rerun()

    reports = st.session_state.get("reports")
    if not reports:
        st.info("Configurez les seuils dans la barre latérale puis lancez le "
                "scan du marché.")
        return

    # -----------------------------------------------------------------------
    # Indicateurs clés
    # -----------------------------------------------------------------------
    scanned = len(reports)
    excluded_financials = sum(1 for r in reports if r.excluded)
    errored = sum(1 for r in reports if r.error and not r.excluded)
    evaluable = [r for r in reports if not r.excluded and not r.error]
    margins = [r.margin_of_safety for r in evaluable
               if r.margin_of_safety is not None]
    retained = [
        r for r in evaluable
        if r.margin_of_safety is not None and r.margin_of_safety >= min_margin
    ]
    retained.sort(key=lambda r: (r.margin_of_safety or 0.0), reverse=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Actions scannées", scanned)
    c2.metric("Actions retenues", len(retained))
    c3.metric("Marge de sécurité moyenne",
              f"{sum(margins) / len(margins):.1f} %" if margins else "n/d")
    c4.metric("Exclues (Financial Services)", excluded_financials)
    c5.metric("Données indisponibles", errored)

    # -----------------------------------------------------------------------
    # Tableau des cibles
    # -----------------------------------------------------------------------
    st.subheader("🎯 Cibles potentielles (triées par marge de sécurité)")

    table_df = pd.DataFrame(rows_for_table(retained))
    if table_df.empty:
        st.warning(
            "Aucune action ne passe les seuils actuels. Élargissez les "
            "curseurs (marge de sécurité minimale notamment) ou relancez le "
            "scan."
        )
    else:
        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True,
            height=min(35 * (len(table_df) + 1), 520),
        )

    # Export CSV ------------------------------------------------------------
    export_cols = ["Ticker", "Nom", "Secteur", "Prix", "Devise",
                   "Valeur Graham", "Marge de sécurité (%)", "PER 3 ans", "P/B",
                   "EV/FCF", "Rachat d'actions", "Score Graham (/7)",
                   "Value moderne"]
    all_evaluable_df = pd.DataFrame(rows_for_table(evaluable))
    if not all_evaluable_df.empty:
        export_df = all_evaluable_df.reindex(columns=export_cols)
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Exporter les résultats en CSV",
            data=csv_bytes,
            file_name="graham_screener_resultats.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # -----------------------------------------------------------------------
    # Fiche détaillée par action
    # -----------------------------------------------------------------------
    st.subheader("🔍 Fiche détaillée")

    evaluable_sorted = sorted(evaluable, key=lambda r: r.ticker)
    if not evaluable_sorted:
        st.warning("Aucune donnée exploitable : tous les titres ont échoué à "
                   "l'étape 2 (secteur financier ou données manquantes).")
        return

    labels = [f"{r.ticker} — {r.name} (score {r.score}/7)"
              for r in evaluable_sorted]
    choice = st.selectbox("Sélectionnez un ticker", labels, index=0)
    selected = evaluable_sorted[labels.index(choice)]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Prix actuel",
              f"{selected.price:.2f} {selected.currency}" if selected.price
              else "n/d")
    d2.metric("Valeur Graham",
              f"{selected.graham_number:.2f}" if selected.graham_number
              else "n/d")
    d3.metric("Marge de sécurité",
              f"{selected.margin_of_safety:.1f} %"
              if selected.margin_of_safety is not None else "n/d")
    d4.metric("Score Graham", f"{selected.score}/7")

    st.markdown(f"**Secteur :** {selected.sector or 'n/d'} &nbsp;|&nbsp; "
                f"**Industrie :** {selected.industry or 'n/d'}")

    st.markdown("#### Critères de Benjamin Graham")
    crit_rows = [{
        "Critère": c.label,
        "Statut": "✅ Validé" if c.passed else "❌ Échoué",
        "Détail": c.detail,
    } for c in selected.criteria]
    st.dataframe(pd.DataFrame(crit_rows), use_container_width=True,
                 hide_index=True)

    if selected.value_modern:
        st.success(
            f"🆕 **Value moderne** : P/B ({selected.pb:.2f}) dépasse le seuil "
            f"de {params.max_pb:.1f} mais EV/FCF = {selected.ev_fcf:.1f} — les "
            "actifs immatériels sont compensés par une génération de "
            "cash-flow solide (adaptation CTO)."
        )
    if selected.buybacks:
        st.info(
            "🇫🇷 **Efficience fiscale CTO** : le nombre d'actions en "
            "circulation a diminué sur la période (rachats d'actions) — plus "
            "avantageux fiscalement sur un CTO français que de gros "
            "dividendes."
        )

    rev = pd.Series(selected.revenue_history, dtype=float).sort_index()
    fcf = pd.Series(selected.fcf_history, dtype=float).sort_index()
    if not rev.empty or not fcf.empty:
        st.markdown(
            "#### Chiffre d'affaires et Free Cash-Flow (exercices annuels)"
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if not rev.empty:
                st.bar_chart(rev.rename("Chiffre d'affaires"))
            else:
                st.caption("Chiffre d'affaires indisponible.")
        with col_b:
            if not fcf.empty:
                st.bar_chart(fcf.rename("Free Cash-Flow"))
            else:
                st.caption("Free Cash-Flow indisponible.")
    else:
        st.caption("Historiques de CA / FCF indisponibles pour ce titre.")

    st.caption(
        "Avertissement : outil pédagogique d'analyse fondamentale. Ne "
        "constitue pas un conseil en investissement. Données Yahoo Finance, "
        "susceptibles d'erreurs ou de retards."
    )


main()
