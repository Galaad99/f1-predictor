from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Dict, List, Tuple

import fastf1
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from f1_predictor.data.fastf1_loader import enable_fastf1_cache
from f1_predictor.model.features import build_race_features
from f1_predictor.signals.detector import Signal, detect_opportunities

logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="F1 Vision — Détection de signaux",
    layout="wide",
)


@st.cache_data(ttl=1800, show_spinner=False)
def get_gp_list(year: int) -> List[str]:
    """
    Récupère la liste des GP pour une année donnée via FastF1 (cachée 30 min).
    """
    try:
        enable_fastf1_cache()
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        return schedule["EventName"].tolist()
    except Exception:
        # Fallback minimaliste pour que le mode demo fonctionne offline
        return ["Bahrain", "Monaco", "Silverstone", "Monza"]


@st.cache_data(ttl=300, show_spinner=False)
def get_signals_cached(
    year: int,
    gp_name: str,
    race_datetime_iso: str,
    min_edge: float,
    min_liquidity: float,
    min_confidence: float,
    dry_run: bool,
    refresh_key: int,
) -> Tuple[List[Signal], datetime]:
    """
    Wrapper caché autour de detect_opportunities.

    Le paramètre `refresh_key` permet de forcer un recalcul malgré le cache.
    """
    race_datetime = datetime.fromisoformat(race_datetime_iso)
    signals = detect_opportunities(
        year=year,
        gp_name=gp_name,
        race_datetime=race_datetime,
        min_edge=min_edge,
        min_liquidity=min_liquidity,
        min_confidence=min_confidence,
        dry_run=dry_run,
    )
    refreshed_at = datetime.now(timezone.utc)
    return signals, refreshed_at


@st.cache_data(ttl=1800, show_spinner=False)
def get_driver_features_cached(year: int, gp_name: str) -> pd.DataFrame:
    """
    Récupère les features de course pour un GP (cachées 30 min).
    """
    try:
        return build_race_features(year, gp_name)
    except Exception:
        return pd.DataFrame()


def _build_sources_status(signals: List[Signal], dry_run: bool) -> Dict[str, bool]:
    """
    Tente de déduire quelles sources sont actives à partir des signaux.
    """
    if dry_run:
        return {
            "FastF1": True,
            "Météo": True,
            "FIA": True,
            "Bookmakers": True,
            "News": True,
        }

    if not signals:
        return {
            "FastF1": False,
            "Météo": False,
            "FIA": False,
            "Bookmakers": False,
            "News": False,
        }

    fastf1_ok = True  # si on a des signaux, FastF1 a tourné
    meteo_ok = any(s.weather_impact for s in signals)
    fia_ok = any(any("Pénalité" in f for f in s.news_flags) for s in signals)
    books_ok = any(s.bookmaker_prob > 0 for s in signals)
    news_ok = any(s.news_flags for s in signals)

    return {
        "FastF1": fastf1_ok,
        "Météo": meteo_ok,
        "FIA": fia_ok,
        "Bookmakers": books_ok,
        "News": news_ok,
    }


def _signals_to_dataframe(signals: List[Signal]) -> pd.DataFrame:
    rows = []
    for s in signals:
        rows.append(
            {
                "Pilote": s.driver,
                "GP": s.gp_name,
                "Type": s.event_type,
                "Marché %": s.market_prob * 100.0,
                "Modèle %": s.model_prob * 100.0,
                "Bookmakers %": s.bookmaker_prob * 100.0,
                "Edge": s.edge * 100.0,
                "Direction": s.direction,
                "Confiance": s.confidence,
                "Liquidité": s.liquidity_usd,
                "Spread": s.spread,
                "Raison": s.signal_reason,
                # Colonnes techniques pour les icônes et le détail
                "_bookmaker_divergence": s.bookmaker_divergence,
                "_weather_impact": s.weather_impact,
                "_news_flags": s.news_flags,
                "_market_id": s.market_id,
                "_platform": s.platform,
                "_timestamp": s.timestamp,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Edge", key=lambda col: col.abs(), ascending=False)
    return df


def _style_signals_dataframe(df: pd.DataFrame) -> "pd.io.formats.style.Styler":
    df_display = df.copy()

    # Icônes
    df_display["⚠️"] = np.where(
        df_display["_bookmaker_divergence"].abs() > 0.10, "⚠️", ""
    )
    df_display["🌧️"] = np.where(
        df_display["_weather_impact"].str.contains("Pluie", na=False), "🌧️", ""
    )
    df_display["🚨"] = [
        "🚨"
        if any("Pénalité" in flag and "confirmée" in flag for flag in flags)
        else ""
        for flags in df_display["_news_flags"]
    ]

    cols_order = [
        "Pilote",
        "GP",
        "Type",
        "Marché %",
        "Modèle %",
        "Bookmakers %",
        "Edge",
        "Direction",
        "Confiance",
        "Liquidité",
        "Spread",
        "⚠️",
        "🌧️",
        "🚨",
        "Raison",
    ]
    df_display = df_display[cols_order]

    styler = df_display.style

    # Edge coloré
    def edge_color(val: float) -> str:
        color = "green" if val > 0 else "red"
        return f"color: {color}; font-weight: bold;"

    styler = styler.applymap(edge_color, subset=["Edge"])

    # Confiance en barre de progression
    styler = styler.bar(subset=["Confiance"], color="#4CAF50", vmin=0.0, vmax=1.0)

    return styler


def main() -> None:
    st.title("F1 Vision — Détection de marchés mal pricés")

    # --- SIDEBAR ---
    st.sidebar.header("Paramètres")

    current_year = datetime.now().year
    year = st.sidebar.selectbox(
        "Année",
        options=list(range(current_year - 3, current_year + 1)),
        index=3,
    )

    gp_options = get_gp_list(year)
    gp_name = st.sidebar.selectbox("Grand Prix", options=gp_options)

    market_type = st.sidebar.selectbox(
        "Type de marché",
        options=["Tous", "Victoire", "Podium", "Pole"],
        index=0,
    )

    min_edge = st.sidebar.slider(
        "Edge minimum (%)", min_value=0.0, max_value=30.0, value=5.0, step=0.5
    ) / 100.0
    min_liquidity = st.sidebar.slider(
        "Liquidité minimale (USD)",
        min_value=0,
        max_value=10_000,
        value=1_000,
        step=100,
    )
    min_confidence = st.sidebar.slider(
        "Confiance minimale", min_value=0.0, max_value=1.0, value=0.6, step=0.05
    )

    dry_run = st.sidebar.toggle("Mode demo (dry_run)", value=True)

    # Heure de course (l'utilisateur peut l'ajuster)
    default_race_dt = datetime(current_year, 3, 10, 14, 0)
    race_datetime = st.sidebar.datetime_input(
        "Heure de course (UTC)", value=default_race_dt
    )

    if "refresh_counter" not in st.session_state:
        st.session_state["refresh_counter"] = 0

    if st.sidebar.button("Rafraîchir les données"):
        st.session_state["refresh_counter"] += 1

    refresh_key = st.session_state["refresh_counter"]

    # --- CHARGEMENT DES DONNÉES ---
    with st.spinner("Chargement des données..."):
        try:
            signals, refreshed_at = get_signals_cached(
                year=year,
                gp_name=gp_name,
                race_datetime_iso=race_datetime.replace(tzinfo=timezone.utc).isoformat(),
                min_edge=min_edge,
                min_liquidity=min_liquidity,
                min_confidence=min_confidence,
                dry_run=dry_run,
                refresh_key=refresh_key,
            )
        except Exception as exc:
            st.warning(f"Erreur lors du calcul des signaux: {exc}")
            signals = []
            refreshed_at = datetime.now(timezone.utc)

    st.sidebar.markdown(
        f"**Dernier refresh :** {refreshed_at.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    )

    sources_status = _build_sources_status(signals, dry_run=dry_run)
    missing_sources = [name for name, ok in sources_status.items() if not ok]
    if missing_sources and not dry_run:
        st.warning(
            "Certaines sources sont indisponibles : " + ", ".join(missing_sources)
        )

    # --- SECTION 1 : MÉTRIQUES RÉSUMÉES ---
    st.subheader("Métriques résumées")
    col1, col2, col3, col4, col5 = st.columns(5)

    n_opps = len(signals)
    avg_edge = float(
        np.mean([abs(s.edge) for s in signals]) if signals else 0.0
    )
    best_signal = max(signals, key=lambda s: abs(s.edge), default=None)

    col1.metric("Opportunités détectées", n_opps)
    col2.metric("Edge moyen", f"{avg_edge*100:.2f}%")
    if best_signal:
        col3.metric(
            "Meilleure opportunité",
            f"{best_signal.driver} ({best_signal.platform})",
            f"{best_signal.edge*100:.2f}%",
        )
    else:
        col3.metric("Meilleure opportunité", "—", "0.00%")

    # Sources actives
    for i, (name, ok) in enumerate(sources_status.items()):
        col = [col4, col5][i % 2]
        status_str = "✅" if ok else "❌"
        col.metric(name, status_str)

    # --- SECTION 2 : TABLEAU PRINCIPAL ---
    st.subheader("Signaux détectés")

    df_signals = _signals_to_dataframe(signals)

    # Filtre type de marché (pour l'instant seulement "win")
    if market_type != "Tous" and not df_signals.empty:
        # Pour l'instant tous les signaux sont de type "win"
        # Placeholder pour future extension podium/pole
        pass

    if df_signals.empty:
        st.info("Aucun signal ne correspond aux filtres actuels.")
        return

    styler = _style_signals_dataframe(df_signals)
    st.dataframe(styler, use_container_width=True, hide_index=True)

    # Export CSV
    csv_data = df_signals.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Exporter en CSV",
        data=csv_data,
        file_name=f"signals_{year}_{gp_name}.csv",
        mime="text/csv",
    )

    # --- SECTION 3 : DÉTAIL D'UN SIGNAL ---
    st.subheader("Détail d'un signal")

    # Sélection de la ligne via selectbox (au lieu du clic direct)
    if "selected_signal_idx" not in st.session_state:
        st.session_state["selected_signal_idx"] = 0

    idx_options = list(range(len(df_signals)))

    def _format_signal_label(i: int) -> str:
        row = df_signals.iloc[i]
        return f"{row['Pilote']} — {row['GP']} ({row['Type']}) [{row['Edge']:.1f}%]"

    selected_idx = st.selectbox(
        "Choisir un signal",
        options=idx_options,
        index=min(st.session_state["selected_signal_idx"], len(idx_options) - 1),
        format_func=_format_signal_label,
    )
    st.session_state["selected_signal_idx"] = selected_idx

    row_sel = df_signals.iloc[selected_idx]
    driver_sel = str(row_sel["Pilote"])

    # 3a. Graphique Plotly
    fig = go.Figure()
    fig.add_bar(
        name="Marché",
        x=["Marché"],
        y=[row_sel["Marché %"]],
        marker_color="steelblue",
    )
    fig.add_bar(
        name="Modèle",
        x=["Modèle"],
        y=[row_sel["Modèle %"]],
        marker_color="seagreen",
    )
    fig.add_bar(
        name="Bookmakers",
        x=["Bookmakers"],
        y=[row_sel["Bookmakers %"]],
        marker_color="gray",
    )
    fig.update_layout(
        barmode="group",
        yaxis_title="Probabilité (%)",
        showlegend=True,
        title=f"Comparaison des probabilités — {driver_sel} ({gp_name})",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Spread: {row_sel['Spread']:.3f} | Liquidité: {row_sel['Liquidité']:.0f} USD"
    )

    # 3b. Décomposition du signal
    weather_impact = df_signals["_weather_impact"].iloc[selected_idx]
    news_flags = df_signals["_news_flags"].iloc[selected_idx]
    direction = df_signals["Direction"].iloc[selected_idx]
    reason = df_signals["Raison"].iloc[selected_idx]

    if weather_impact:
        st.info(weather_impact)

    if news_flags:
        for flag in news_flags:
            if "Pénalité" in flag:
                st.warning(flag)
            else:
                st.write(flag)

    if direction == "OVER":
        st.error(reason)
    else:
        st.success(reason)

    # 3c. Features brutes
    with st.expander("Données du modèle (features FastF1)"):
        feats_df = get_driver_features_cached(year, gp_name)
        if feats_df.empty:
            st.info("Impossible de récupérer les features pour ce GP.")
        else:
            row_feat = feats_df.loc[feats_df["driver_id"] == driver_sel]
            if row_feat.empty:
                st.info("Aucune feature trouvée pour ce pilote.")
            else:
                cols = [
                    "quali_position",
                    "quali_gap_to_pole",
                    "circuit_win_rate",
                    "circuit_podium_rate",
                    "recent_form_score",
                    "dnf_rate",
                ]
                subset = row_feat[cols].T
                subset.columns = ["valeur"]
                st.table(subset)

    # --- SECTION 4 : VUE MARCHÉ GLOBALE ---
    with st.expander("Tous les pilotes — vue globale marché vs modèle"):
        best_by_driver: Dict[str, Signal] = {}
        for s in signals:
            cur = best_by_driver.get(s.driver)
            if cur is None or abs(s.edge) > abs(cur.edge):
                best_by_driver[s.driver] = s

        if not best_by_driver:
            st.info("Aucune donnée pour la vue globale.")
        else:
            drivers = list(best_by_driver.keys())
            model_probs = np.array([best_by_driver[d].model_prob * 100.0 for d in drivers])
            market_probs = np.array([best_by_driver[d].market_prob * 100.0 for d in drivers])
            edges = np.array([best_by_driver[d].edge for d in drivers])

            order = np.argsort(-edges)  # tri par edge décroissant
            drivers_ord = [drivers[i] for i in order]
            model_ord = model_probs[order]
            market_ord = market_probs[order]

            fig_all = go.Figure()
            fig_all.add_bar(
                name="Modèle",
                y=drivers_ord,
                x=model_ord,
                orientation="h",
                marker_color="seagreen",
            )
            fig_all.add_bar(
                name="Marché",
                y=drivers_ord,
                x=market_ord,
                orientation="h",
                marker_color="steelblue",
            )
            fig_all.update_layout(
                barmode="group",
                xaxis_title="Probabilité (%)",
                yaxis_title="Pilote",
                title=f"Vue globale marché vs modèle — {gp_name}",
            )
            st.plotly_chart(fig_all, use_container_width=True)


if __name__ == "__main__":
    main()

