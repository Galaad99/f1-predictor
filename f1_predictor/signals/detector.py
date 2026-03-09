from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from ..data.weather import WeatherData, compute_weather_adjustment, get_race_weather
from ..data.fia_scraper import Penalty, apply_grid_penalties, get_grid_penalties
from ..data.news import WeekendContext, get_weekend_context
from ..data.bookmakers import (
    compute_bookmaker_divergence,
    get_consensus_probabilities,
)
from ..model.features import build_race_features
from ..model.probability import compute_win_probabilities
from ..markets.polymarket import MarketData as PolyMarketData, PolymarketClient
from ..markets.kalshi import KalshiClient, MarketData as KalshiMarketData

logger = logging.getLogger(__name__)


DRIVER_NAME_MAP: Dict[str, str] = {
    # Mapping d'abréviation -> nom de famille (liste non exhaustive)
    "VER": "Verstappen",
    "PER": "Perez",
    "HAM": "Hamilton",
    "RUS": "Russell",
    "LEC": "Leclerc",
    "SAI": "Sainz",
    "NOR": "Norris",
    "PIA": "Piastri",
    "ALO": "Alonso",
    "STR": "Stroll",
    "OCO": "Ocon",
    "GAS": "Gasly",
    "ALB": "Albon",
    "SAR": "Sargeant",
    "BOT": "Bottas",
    "ZHO": "Zhou",
    "HUL": "Hulkenberg",
    "MAG": "Magnussen",
    "TSU": "Tsunoda",
    "RIC": "Ricciardo",
    "LAW": "Lawson",
}

FUZZY_THRESHOLD: int = 85


@dataclass(slots=True)
class Signal:
    market_id: str
    platform: str
    event_type: str  # "win", "podium", "pole"
    driver: str
    gp_name: str
    market_prob: float
    model_prob: float
    edge: float
    direction: str  # "UNDER" ou "OVER"
    confidence: float
    liquidity_usd: float
    spread: float
    bookmaker_prob: float
    bookmaker_divergence: float
    weather_impact: str
    news_flags: List[str]
    signal_reason: str
    timestamp: datetime


def _match_driver_to_text(text: str, drivers: List[str]) -> Tuple[Optional[str], float]:
    """
    Fuzzy matching entre une chaîne de texte (question de marché) et un pilote.

    On utilise principalement les noms de famille mappés depuis les abréviations.
    Retourne (driver_id, score_fuzzy) ou (None, 0.0) si aucun match au-dessus du seuil.
    """
    if not drivers:
        return None, 0.0

    candidates: Dict[str, str] = {}
    for drv in drivers:
        lname = DRIVER_NAME_MAP.get(drv, drv)
        candidates[drv] = lname

    choices = list(candidates.values())
    if not choices:
        return None, 0.0

    best = process.extractOne(
        text,
        choices,
        scorer=fuzz.WRatio,
    )
    if not best:
        return None, 0.0

    matched_name, score, _ = best
    if score < FUZZY_THRESHOLD:
        return None, float(score)

    # Retrouve l'abbr correspondant
    for drv, name in candidates.items():
        if name == matched_name:
            return drv, float(score)

    return None, float(score)


def _apply_weather_adjustment(
    base_probs: pd.Series,
    weather: WeatherData,
) -> Tuple[pd.Series, Dict[str, float], bool]:
    """
    Applique les multiplicateurs météo aux probabilités de base.

    Retourne (probs_ajustées, multiplicateurs_par_pilote, source_ok).
    """
    try:
        multipliers = compute_weather_adjustment(weather)
    except Exception as exc:  # pragma: no cover - garde-fou
        logger.warning("Échec de compute_weather_adjustment: %s", exc)
        return base_probs, {}, False

    if not multipliers:
        return base_probs, {}, True

    probs = base_probs.copy().astype(float)
    for drv, m in multipliers.items():
        if drv in probs.index:
            probs.loc[drv] *= float(m)

    total = probs.sum()
    if total > 0.0:
        probs /= total

    return probs, multipliers, True


def _apply_news_adjustments(
    base_probs: pd.Series,
    context: WeekendContext,
) -> Tuple[pd.Series, List[str], bool]:
    """
    Applique des ajustements simples basés sur les infos de `WeekendContext`.

    Stratégie MVP :
    - Problèmes mécaniques:
        severity = low   -> facteur 0.97
        severity = medium-> facteur 0.90
        severity = high  -> facteur 0.80
      Le champ `driver` du contexte est supposé aligné avec `driver_id` ou
      ignoré s'il ne l'est pas.
    - Pénalités: considérées déjà traitées via FIA / apply_grid_penalties,
      on ne les double pas ici.
    """
    probs = base_probs.copy().astype(float)
    news_flags: List[str] = []

    if context is None:
        return probs, news_flags, False

    severity_to_factor = {
        "low": 0.97,
        "medium": 0.90,
        "high": 0.80,
    }

    try:
        for issue in context.mechanical_issues:
            driver = str(issue.get("driver", "")).strip()
            sev = str(issue.get("severity", "")).lower()
            factor = severity_to_factor.get(sev)
            if not driver or factor is None:
                continue
            # On suppose que `driver` correspond à `driver_id` si présent.
            if driver not in probs.index:
                continue
            probs.loc[driver] *= float(factor)
            news_flags.append(f"Problème mécanique {driver} ({sev})")
    except Exception as exc:  # pragma: no cover
        logger.warning("Échec de l'application des news adjustments: %s", exc)
        return base_probs, [], False

    total = probs.sum()
    if total > 0.0:
        probs /= total

    return probs, news_flags, True


async def _fetch_markets_async(
    gp_name: str,
    dry_run: bool = False,
) -> Tuple[List[PolyMarketData], List[KalshiMarketData]]:
    """
    Récupère les marchés F1 sur Polymarket et Kalshi (ou mocks en dry_run).
    """
    if dry_run:
        poly_mock: List[PolyMarketData] = [
            {
                "market_id": "poly-mock-1",
                "question": f"{gp_name} - Max Verstappen wins the race",
                "end_date": "",
                "yes_price": 0.6,
                "no_price": 0.4,
                "volume_24h": 10000.0,
                "liquidity": 5000.0,
                "spread": 0.0,
            }
        ]
        kalshi_mock: List[KalshiMarketData] = [
            {
                "market_id": "kalshi-mock-1",
                "question": f"{gp_name} - Lewis Hamilton to win",
                "end_date": "",
                "yes_price": 0.25,
                "no_price": 0.75,
                "volume_24h": 8000.0,
                "liquidity": 3000.0,
                "spread": 0.0,
            }
        ]
        return poly_mock, kalshi_mock

    poly_client = PolymarketClient()
    kalshi_client = KalshiClient()

    try:
        poly_markets, kalshi_markets = await asyncio.gather(
            poly_client.get_f1_markets(),
            kalshi_client.get_f1_markets(),
        )
    finally:
        await asyncio.gather(poly_client.close(), kalshi_client.close())

    return poly_markets, kalshi_markets


def _compute_confidence_score(
    driver_id: str,
    race_features: pd.DataFrame,
    weather: Optional[WeatherData],
    context: Optional[WeekendContext],
    bookmaker_counts: Dict[str, int],
    match_quality: float,
    sources_ok: Dict[str, bool],
) -> float:
    """
    Agrège les différentes composantes de confiance selon les poids spécifiés.
    """
    # Poids cibles
    WEIGHTS = {
        "features": 0.30,
        "weather": 0.20,
        "news": 0.20,
        "bookmakers": 0.20,
        "matching": 0.10,
    }
    total_weight = sum(WEIGHTS.values())

    # 1. data_completeness (features)
    feat_score = 0.0
    if "driver_id" in race_features.columns and "data_completeness" in race_features.columns:
        row = race_features.loc[race_features["driver_id"] == driver_id]
        if not row.empty:
            feat_score = float(row["data_completeness"].iloc[0])

    # 2. weather (1 - uncertainty_score)
    weather_score = 0.0
    if weather is not None and sources_ok.get("weather", False):
        weather_score = 1.0 - float(weather.uncertainty_score)
        weather_score = float(np.clip(weather_score, 0.0, 1.0))

    # 3. news_confidence
    news_score = 0.0
    if context is not None and sources_ok.get("news", False):
        news_score = float(np.clip(context.news_confidence, 0.0, 1.0))

    # 4. bookmakers – basé sur le nombre de books
    books_n = bookmaker_counts.get(driver_id, 0)
    if books_n >= 5:
        book_score = 1.0
    elif books_n >= 3:
        book_score = 0.8
    elif books_n >= 1:
        book_score = 0.5
    else:
        book_score = 0.0

    # 5. matching qualité (fuzzy score / 100)
    match_score = float(np.clip(match_quality / 100.0, 0.0, 1.0))

    # Somme pondérée
    scores = {
        "features": feat_score,
        "weather": weather_score,
        "news": news_score,
        "bookmakers": book_score,
        "matching": match_score,
    }

    # On réduit le poids effectif si une source est indisponible
    effective_weight = 0.0
    weighted_sum = 0.0
    for key, w in WEIGHTS.items():
        ok = True
        if key == "weather":
            ok = sources_ok.get("weather", False)
        elif key == "news":
            ok = sources_ok.get("news", False)
        elif key == "bookmakers":
            ok = sources_ok.get("bookmakers", False)
        elif key == "features":
            ok = sources_ok.get("features", True)
        elif key == "matching":
            ok = sources_ok.get("matching", True)

        if not ok:
            continue

        effective_weight += w
        weighted_sum += w * scores[key]

    if effective_weight == 0.0:
        return 0.0

    conf = weighted_sum / effective_weight

    # Pénalité additionnelle si < 3 bookmakers
    if books_n < 3 and sources_ok.get("bookmakers", False):
        conf -= 0.2

    return float(np.clip(conf, 0.0, 1.0))


def _build_weather_impact_string(
    driver_id: str,
    multipliers: Dict[str, float],
    weather: Optional[WeatherData],
) -> str:
    if not weather or not multipliers:
        return ""
    if driver_id not in multipliers:
        return ""
    m = multipliers[driver_id]
    delta_pct = (m - 1.0) * 100.0
    cond = "Pluie prévue" if weather.is_wet_race else "Conditions stables"
    return f"{cond} — ajustement météo {delta_pct:+.1f}%"


def _build_signal_reason(
    driver_id: str,
    gp_name: str,
    model_prob: float,
    market_prob: float,
    bookmaker_prob: float,
    confidence: float,
    weather_impact: str,
    news_flags: List[str],
) -> str:
    parts: List[str] = []
    parts.append(f"{gp_name} | pilote {driver_id}")
    parts.append(f"Bookmakers: {bookmaker_prob*100:.1f}% vs modèle: {model_prob*100:.1f}%")
    if weather_impact:
        parts.append(weather_impact)
    if news_flags:
        parts.extend(news_flags)
    parts.append(f"Confiance: {confidence:.2f}")
    return " | ".join(parts)


def detect_opportunities(
    year: int,
    gp_name: str,
    race_datetime: datetime,
    min_edge: float = 0.05,
    min_liquidity: float = 1000.0,
    min_confidence: float = 0.6,
    dry_run: bool = False,
) -> List[Signal]:
    """
    Détecte les opportunités de value bet entre le modèle et les marchés.
    """
    logger.info("Détection d'opportunités pour %s %s", gp_name, year)

    # 0. Features + probas de base
    sources_ok: Dict[str, bool] = {
        "features": True,
        "weather": True,
        "news": True,
        "bookmakers": True,
        "matching": True,
    }

    if dry_run:
        # Jeu de données minimaliste pour tests
        drivers = ["VER", "HAM", "NOR"]
        base_probs = pd.Series(
            [0.5, 0.3, 0.2], index=drivers, name="win_probability"
        )
        race_features = pd.DataFrame(
            {
                "driver_id": drivers,
                "data_completeness": [0.9, 0.8, 0.85],
            }
        )
        logger.info("Mode dry_run: utilisation de probas de base mockées.")
    else:
        logger.info("Étape 1: construction des features de course.")
        race_features = build_race_features(year, gp_name)
        if race_features.empty:
            logger.info("Aucun résultat de course disponible, arrêt.")
            return []
        logger.info("Étape 2: calcul des probas de victoire de base.")
        base_probs = compute_win_probabilities(race_features)

    # 2. Météo
    logger.info("Étape 3: récupération de la météo de course.")
    circuit_name = gp_name  # simplification : GP name ≈ nom de circuit
    weather: Optional[WeatherData]
    try:
        weather = get_race_weather(circuit_name, race_datetime) if not dry_run else WeatherData(
            temperature_c=25.0,
            precipitation_mm=0.0,
            wind_speed_kmh=10.0,
            is_wet_race=False,
            uncertainty_score=0.3,
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Échec de get_race_weather: %s", exc)
        weather = None
        sources_ok["weather"] = False

    logger.info("Étape 4: application des ajustements météo.")
    weather_multipliers: Dict[str, float] = {}
    if weather is not None:
        base_probs, weather_multipliers, ok = _apply_weather_adjustment(
            base_probs, weather
        )
        sources_ok["weather"] = ok
    else:
        sources_ok["weather"] = False

    # 4. Pénalités grille (FIA)
    logger.info("Étape 5: récupération des pénalités de grille FIA/F1.")
    try:
        penalties: List[Penalty] = get_grid_penalties(year, gp_name) if not dry_run else []
    except Exception as exc:  # pragma: no cover
        logger.warning("Échec de get_grid_penalties: %s", exc)
        penalties = []
        sources_ok["fia"] = False

    logger.info("Étape 6: application des pénalités de grille.")
    if penalties:
        base_probs = apply_grid_penalties(base_probs, penalties)

    # 6-7. Contexte news
    logger.info("Étape 7: récupération du contexte news via Claude.")
    try:
        context: Optional[WeekendContext] = (
            get_weekend_context(gp_name, year) if not dry_run else WeekendContext(
                penalties=[],
                mechanical_issues=[],
                weather_alerts=[],
                strategy_notes=[],
                news_confidence=0.0,
                retrieved_at=datetime.now(timezone.utc),
            )
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Échec de get_weekend_context: %s", exc)
        context = None
        sources_ok["news"] = False

    logger.info("Étape 8: application des ajustements liés aux news.")
    news_flags_global: List[str] = []
    if context is not None:
        base_probs, news_flags_global, ok = _apply_news_adjustments(
            base_probs, context
        )
        sources_ok["news"] = ok
    else:
        sources_ok["news"] = False

    # 8-9. Bookmakers & divergence
    logger.info("Étape 9: récupération des probabilités consensus bookmakers.")
    try:
        bookmaker_probs = (
            get_consensus_probabilities(gp_name)
            if not dry_run
            else pd.Series(
                [0.4, 0.35, 0.25],
                index=base_probs.index,
                name="bookmaker_consensus_prob",
            )
        )
        sources_ok["bookmakers"] = not bookmaker_probs.empty
    except Exception as exc:  # pragma: no cover
        logger.warning("Échec de get_consensus_probabilities: %s", exc)
        bookmaker_probs = pd.Series(dtype=float)
        sources_ok["bookmakers"] = False

    bookmaker_counts: Dict[str, int] = {}
    if hasattr(bookmaker_probs, "attrs"):
        bookmaker_counts = bookmaker_probs.attrs.get("bookmaker_counts", {}) or {}

    logger.info("Étape 10: calcul de la divergence modèle vs bookmakers.")
    if not bookmaker_probs.empty:
        divergence = compute_bookmaker_divergence(base_probs, bookmaker_probs)
    else:
        divergence = pd.Series(
            np.zeros(len(base_probs)), index=base_probs.index, name="bookmaker_divergence"
        )

    # 10. Polymarket & Kalshi
    logger.info("Étape 11: récupération des marchés Polymarket et Kalshi.")
    try:
        poly_markets, kalshi_markets = asyncio.run(
            _fetch_markets_async(gp_name, dry_run=dry_run)
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Échec de la récupération des marchés: %s", exc)
        poly_markets, kalshi_markets = [], []
        sources_ok["markets"] = False
    else:
        sources_ok["markets"] = bool(poly_markets or kalshi_markets)

    drivers = list(base_probs.index)

    def _signals_from_markets(
        markets: List[Dict[str, Any]],
        platform: str,
    ) -> List[Signal]:
        results: List[Signal] = []
        for m in markets:
            question = str(m.get("question", ""))
            market_id = str(m.get("market_id", ""))
            liquidity = float(m.get("liquidity", 0.0) or 0.0)
            spread = float(m.get("spread", 0.0) or 0.0)
            market_prob = float(m.get("yes_price", 0.0) or 0.0)

            if liquidity < min_liquidity:
                continue

            driver_id, match_score = _match_driver_to_text(question, drivers)
            if not driver_id:
                continue

            model_prob = float(base_probs.get(driver_id, np.nan))
            if not np.isfinite(model_prob):
                continue

            edge = model_prob - market_prob
            if abs(edge) < min_edge:
                continue

            direction = "OVER" if edge > 0 else "UNDER"

            bm_prob = float(bookmaker_probs.get(driver_id, np.nan)) if not bookmaker_probs.empty else float("nan")
            bm_div = float(divergence.get(driver_id, 0.0))

            weather_impact = _build_weather_impact_string(
                driver_id, weather_multipliers, weather
            )

            confidence = _compute_confidence_score(
                driver_id=driver_id,
                race_features=race_features,
                weather=weather,
                context=context,
                bookmaker_counts=bookmaker_counts,
                match_quality=match_score,
                sources_ok=sources_ok,
            )

            if confidence < min_confidence:
                continue

            # Construction des news_flags spécifiques
            news_flags = list(news_flags_global)
            if penalties:
                for p in penalties:
                    if p.driver_id == driver_id:
                        src = "FIA" if p.confidence >= 0.9 else "News"
                        news_flags.append(
                            f"Pénalité {driver_id} -{p.positions_lost} places ({src})"
                        )

            signal_reason = _build_signal_reason(
                driver_id=driver_id,
                gp_name=gp_name,
                model_prob=model_prob,
                market_prob=market_prob,
                bookmaker_prob=bm_prob if np.isfinite(bm_prob) else 0.0,
                confidence=confidence,
                weather_impact=weather_impact,
                news_flags=news_flags,
            )

            results.append(
                Signal(
                    market_id=market_id,
                    platform=platform,
                    event_type="win",
                    driver=driver_id,
                    gp_name=gp_name,
                    market_prob=market_prob,
                    model_prob=model_prob,
                    edge=edge,
                    direction=direction,
                    confidence=confidence,
                    liquidity_usd=liquidity,
                    spread=spread,
                    bookmaker_prob=bm_prob if np.isfinite(bm_prob) else 0.0,
                    bookmaker_divergence=bm_div,
                    weather_impact=weather_impact,
                    news_flags=news_flags,
                    signal_reason=signal_reason,
                    timestamp=datetime.now(timezone.utc),
                )
            )

        return results

    signals: List[Signal] = []
    signals.extend(_signals_from_markets(poly_markets, platform="polymarket"))
    signals.extend(_signals_from_markets(kalshi_markets, platform="kalshi"))

    # Tri par |edge| décroissant
    signals.sort(key=lambda s: abs(s.edge), reverse=True)

    logger.info("Nombre de signaux détectés: %d", len(signals))
    return signals


