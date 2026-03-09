from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import os
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


ODDS_API_BASE_URL: str = "https://api.the-odds-api.com/v4"
ODDS_CACHE_TTL_SECONDS: int = 900  # 15 minutes


_ODDS_CACHE: Dict[str, Tuple[datetime, pd.DataFrame]] = {}


def _normalize_gp_key(gp_name: str) -> str:
    return gp_name.strip().lower()


def _get_api_key() -> str | None:
    load_dotenv()
    api_key = os.getenv("ODDS_API_KEY")
    if not api_key:
        logger.error("ODDS_API_KEY manquante dans l'environnement/.env.")
        return None
    return api_key


def _fetch_upcoming_odds(api_key: str) -> List[Dict[str, Any]]:
    """
    Récupère les cotes 'outrights' pour tous les sports à venir.

    On filtrera ensuite côté code pour ne garder que la F1.
    """
    url = f"{ODDS_API_BASE_URL}/sports/upcoming/odds"
    params = {
        "apiKey": api_key,
        "regions": "us,uk,eu",  # couverture large
        "markets": "outrights",
        "oddsFormat": "decimal",
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        logger.warning("Erreur HTTP The Odds API (upcoming odds): %s", exc)
        return []

    if not isinstance(data, list):
        logger.warning("Format inattendu pour /sports/upcoming/odds: %s", type(data))
        return []

    return data


def _filter_f1_events(all_events: List[Dict[str, Any]], gp_name: str) -> List[Dict[str, Any]]:
    """
    Filtre la liste d'événements pour ne garder que ceux de F1 correspondant
    au Grand Prix demandé.
    """
    gp_key = gp_name.lower()
    f1_events: List[Dict[str, Any]] = []

    for ev in all_events:
        sport_title = str(ev.get("sport_title", "")).lower()
        description = str(ev.get("description", "")).lower()
        home_team = str(ev.get("home_team", "")).lower()
        away_team = str(ev.get("away_team", "")).lower()

        # Heuristique pour identifier la F1
        if "formula 1" not in sport_title and "f1" not in sport_title:
            continue

        # On essaie d'associer l'événement au GP ciblé
        if gp_key not in description and gp_key not in home_team and gp_key not in away_team:
            continue

        f1_events.append(ev)

    return f1_events


def get_f1_odds(gp_name: str) -> pd.DataFrame:
    """
    Récupère les cotes F1 (vainqueur) pour un Grand Prix donné via The Odds API.

    Les colonnes retournées sont :
    - driver : nom du pilote (tel que fourni par l'API)
    - bookmaker : identifiant ou nom du bookmaker
    - win_odds : cote décimale
    - implied_prob : probabilité implicite normalisée (somme=1 par bookmaker)

    La réponse est mise en cache 15 minutes pour limiter la consommation
    de requêtes (plan gratuit).
    """
    key = _normalize_gp_key(gp_name)
    now = datetime.now(timezone.utc)

    cached = _ODDS_CACHE.get(key)
    if cached is not None:
        ts, df = cached
        if (now - ts) <= timedelta(seconds=ODDS_CACHE_TTL_SECONDS):
            return df.copy()

    api_key = _get_api_key()
    if not api_key:
        # Erreur déjà loggée
        empty_df = pd.DataFrame(columns=["driver", "bookmaker", "win_odds", "implied_prob"])
        _ODDS_CACHE[key] = (now, empty_df)
        return empty_df

    all_events = _fetch_upcoming_odds(api_key)
    if not all_events:
        empty_df = pd.DataFrame(columns=["driver", "bookmaker", "win_odds", "implied_prob"])
        _ODDS_CACHE[key] = (now, empty_df)
        return empty_df

    f1_events = _filter_f1_events(all_events, gp_name)
    if not f1_events:
        logger.info("Aucun événement F1 trouvé dans The Odds API pour %s", gp_name)
        empty_df = pd.DataFrame(columns=["driver", "bookmaker", "win_odds", "implied_prob"])
        _ODDS_CACHE[key] = (now, empty_df)
        return empty_df

    rows: List[Dict[str, Any]] = []

    for ev in f1_events:
        bookmakers = ev.get("bookmakers") or []
        for bm in bookmakers:
            bookmaker_key = str(bm.get("key") or bm.get("title") or "unknown")
            markets = bm.get("markets") or []
            for market in markets:
                market_key = str(market.get("key", ""))
                if market_key not in {"outrights", "h2h"}:
                    continue
                outcomes = market.get("outcomes") or []
                for outcome in outcomes:
                    driver = str(outcome.get("name") or "UNKNOWN")
                    try:
                        odds = float(outcome.get("price", 0.0))
                    except (TypeError, ValueError):
                        continue
                    if odds <= 1.0:
                        # Cote décimale invalide
                        continue
                    implied = 1.0 / odds
                    rows.append(
                        {
                            "driver": driver,
                            "bookmaker": bookmaker_key,
                            "win_odds": odds,
                            "implied_prob": implied,
                        }
                    )

    if not rows:
        df_empty = pd.DataFrame(columns=["driver", "bookmaker", "win_odds", "implied_prob"])
        _ODDS_CACHE[key] = (now, df_empty)
        return df_empty

    df = pd.DataFrame(rows)

    # Normalisation par bookmaker pour retirer la marge
    def _normalize_group(group: pd.DataFrame) -> pd.DataFrame:
        total = group["implied_prob"].sum()
        if total > 0:
            group = group.copy()
            group["implied_prob"] = group["implied_prob"] / total
        return group

    df = df.groupby("bookmaker", group_keys=False).apply(_normalize_group)

    _ODDS_CACHE[key] = (now, df)
    return df.copy()


def get_consensus_probabilities(gp_name: str) -> pd.Series:
    """
    Calcule les probabilités consensus (moyenne) des bookmakers pour un GP.

    Parameters
    ----------
    gp_name:
        Nom du Grand Prix (ex. "Monaco").

    Returns
    -------
    pandas.Series
        Série indexée par `driver` avec les probabilités consensus.

    Notes
    -----
    - Log le nombre de bookmakers distincts par pilote.
    - Si un pilote a moins de 3 bookmakers disponibles, l'information
      est encodée dans `series.attrs["bookmaker_counts"]` pour
      permettre un ajustement ultérieur du `confidence_score`
      (par exemple `-0.2` comme décrit dans les contraintes).
    """
    df = get_f1_odds(gp_name)
    if df.empty:
        return pd.Series(dtype=float, name="bookmaker_consensus_prob")

    # Nombre de bookmakers par pilote
    book_counts = df.groupby("driver")["bookmaker"].nunique()
    logger.info(
        "Couverture bookmakers pour %s : %s",
        gp_name,
        {d: int(c) for d, c in book_counts.items()},
    )

    consensus = df.groupby("driver")["implied_prob"].mean()
    consensus.name = "bookmaker_consensus_prob"

    # On expose les comptes via les attrs pour être utilisés ailleurs
    consensus.attrs["bookmaker_counts"] = {d: int(c) for d, c in book_counts.items()}

    return consensus


def compute_bookmaker_divergence(
    model_probs: pd.Series,
    bookmaker_probs: pd.Series,
) -> pd.Series:
    """
    Calcule l'écart entre le modèle et le consensus bookmaker.

    L'écart retourné est :
        divergence = model_prob - bookmaker_prob

    Un écart absolu supérieur à 0.10 (|divergence| > 0.10) peut être
    interprété comme une divergence forte ("HIGH_DIVERGENCE") et doit
    être traité avec prudence au niveau du Signal.

    Parameters
    ----------
    model_probs:
        Série de probabilités du modèle, indexée par `driver_id`.
    bookmaker_probs:
        Série de probabilités consensus des bookmakers, indexée par `driver_id`.

    Returns
    -------
    pandas.Series
        Série `divergence` alignée sur l'union des indices.
    """
    all_drivers = model_probs.index.union(bookmaker_probs.index)

    m = model_probs.reindex(all_drivers).astype(float)
    b = bookmaker_probs.reindex(all_drivers).astype(float)

    divergence = m - b
    divergence.name = "bookmaker_divergence"

    high_div_flags = divergence.abs() > 0.10
    n_high = int(high_div_flags.sum())
    if n_high > 0:
        logger.info("Divergence élevée détectée pour %d pilotes.", n_high)

    # On expose les flags via attrs pour utilisation en aval.
    divergence.attrs["high_divergence_flags"] = {
        d: bool(flag) for d, flag in high_div_flags.items()
    }

    return divergence


