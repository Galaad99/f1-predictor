from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from typing import Any, Dict, List, Tuple

import httpx
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


CLAUDE_MODEL: str = "claude-sonnet-4-20250514"
ANTHROPIC_API_URL: str = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION: str = "2023-06-01"
CACHE_TTL_SECONDS: int = 3600


@dataclass(slots=True)
class WeekendContext:
    """
    Contexte d'un week-end de Grand Prix basé sur les news F1.

    Attributes
    ----------
    penalties:
        Liste de dicts du type {"driver": str, "positions": int, "confirmed": bool}.
    mechanical_issues:
        Liste de dicts du type {"driver": str, "severity": "low"|"medium"|"high"}.
    weather_alerts:
        Liste de messages texte liés à la météo.
    strategy_notes:
        Liste de notes contextuelles (pneus, stratégies, déclarations équipes...).
    news_confidence:
        Score de confiance global renvoyé par Claude (0-1).
    retrieved_at:
        Timestamp de récupération (UTC).

    Exemple
    -------
    >>> from f1_predictor.data.news import get_weekend_context
    >>> ctx = get_weekend_context("Monaco", 2024)
    >>> isinstance(ctx.penalties, list)
    True
    """

    penalties: List[Dict[str, Any]]
    mechanical_issues: List[Dict[str, Any]]
    weather_alerts: List[str]
    strategy_notes: List[str]
    news_confidence: float
    retrieved_at: datetime


# Cache simple en mémoire : clé (gp_name_normalized, year) -> (retrieved_at, context)
_CACHE: Dict[Tuple[str, int], Tuple[datetime, WeekendContext]] = {}


def _cache_key(gp_name: str, year: int) -> Tuple[str, int]:
    return (gp_name.strip().lower(), int(year))


def _empty_context(confidence: float = 0.0) -> WeekendContext:
    return WeekendContext(
        penalties=[],
        mechanical_issues=[],
        weather_alerts=[],
        strategy_notes=[],
        news_confidence=float(confidence),
        retrieved_at=datetime.now(timezone.utc),
    )


def _parse_weekend_context_json(raw_json: str) -> WeekendContext:
    """
    Parse robuste de la réponse JSON renvoyée par Claude.
    """
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.warning("Échec de parsing JSON WeekendContext: %s", exc)
        return _empty_context(0.0)

    penalties = data.get("penalties") or []
    if not isinstance(penalties, list):
        penalties = []

    mechanical_issues = data.get("mechanical_issues") or []
    if not isinstance(mechanical_issues, list):
        mechanical_issues = []

    weather_alerts_raw = data.get("weather_alerts") or []
    if not isinstance(weather_alerts_raw, list):
        weather_alerts_raw = []
    weather_alerts: List[str] = [str(x) for x in weather_alerts_raw]

    strategy_notes_raw = data.get("strategy_notes") or []
    if not isinstance(strategy_notes_raw, list):
        strategy_notes_raw = []
    strategy_notes: List[str] = [str(x) for x in strategy_notes_raw]

    confidence_val = data.get("confidence", 0.0)
    try:
        confidence = float(confidence_val)
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = float(max(0.0, min(1.0, confidence)))

    return WeekendContext(
        penalties=penalties,
        mechanical_issues=mechanical_issues,
        weather_alerts=weather_alerts,
        strategy_notes=strategy_notes,
        news_confidence=confidence,
        retrieved_at=datetime.now(timezone.utc),
    )


def _fetch_from_claude(gp_name: str, year: int) -> WeekendContext:
    """
    Appelle l'API Claude avec web search activé pour récupérer le contexte F1.
    """
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        logger.error("ANTHROPIC_API_KEY manquante dans l'environnement/.env.")
        return _empty_context(0.0)

    system_prompt = (
        "Tu es un analyste F1. Pour le GP de {gp_name} {year}, "
        "recherche et structure les informations suivantes :\n"
        "1. Pénalités de grille confirmées ou rumeurs\n"
        "2. Problèmes mécaniques signalés pendant les essais libres\n"
        "3. Conditions météo prévues pour la course\n"
        "4. Informations stratégiques notables (équipes, pneumatiques)\n"
        "5. Incidents ou accidents pendant le week-end\n\n"
        "Réponds uniquement en JSON avec ce format :\n"
        "{{\n"
        "  \"penalties\": [{{\"driver\": \"\", \"positions\": 0, \"confirmed\": true}}],\n"
        "  \"mechanical_issues\": [{{\"driver\": \"\", \"severity\": \"low\"}}],\n"
        "  \"weather_alerts\": [\"\"],\n"
        "  \"strategy_notes\": [\"\"],\n"
        "  \"confidence\": 0.0\n"
        "}}"
    ).format(gp_name=gp_name, year=year)

    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_API_VERSION,
        "content-type": "application/json",
        # Active les outils (dont web_search) si disponibles côté API.
        "anthropic-beta": "tools-2024-04-04",
    }

    payload: Dict[str, Any] = {
        "model": CLAUDE_MODEL,
        "max_tokens": 1024,
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": "Analyse le contexte du week-end pour ce Grand Prix.",
            }
        ],
        # Indication à Claude qu'il peut utiliser la recherche web.
        "tools": [
            {
                "name": "web_search",
                "description": "Search the web for up-to-date Formula 1 news and information.",
                "input_schema": {"type": "object", "properties": {}},
            }
        ],
        "tool_choice": "auto",
    }

    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(ANTHROPIC_API_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        logger.error("Erreur lors de l'appel à l'API Claude: %s", exc)
        return _empty_context(0.0)

    # La structure de réponse Anthropic contient typiquement `content` qui est une liste
    # de blocs, dont certains de type "text".
    content_blocks = data.get("content", [])
    text_parts: List[str] = []
    for block in content_blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            text_parts.append(str(block.get("text", "")))

    if not text_parts:
        logger.warning("Réponse Claude sans contenu texte exploitable.")
        return _empty_context(0.0)

    raw_json = "".join(text_parts).strip()
    if not raw_json:
        logger.warning("Réponse Claude vide après concaténation du texte.")
        return _empty_context(0.0)

    ctx = _parse_weekend_context_json(raw_json)
    # Si Claude n'a trouvé aucune info utile, on force la confiance à 0.0.
    if (
        not ctx.penalties
        and not ctx.mechanical_issues
        and not ctx.weather_alerts
        and not ctx.strategy_notes
    ):
        ctx.news_confidence = 0.0
    return ctx


def get_weekend_context(gp_name: str, year: int) -> WeekendContext:
    """
    Récupère (avec cache 1h) le contexte d'un week-end de GP via Claude.

    Parameters
    ----------
    gp_name:
        Nom du Grand Prix (ex. "Monaco").
    year:
        Année du championnat (ex. 2024).

    Returns
    -------
    WeekendContext
        Objet contenant les pénalités, problèmes mécaniques, météo,
        notes de stratégie et un score de confiance.

    Exemple
    -------
    >>> from f1_predictor.data.news import get_weekend_context
    >>> ctx = get_weekend_context("Monaco", 2024)
    >>> isinstance(ctx, WeekendContext)
    True
    """
    key = _cache_key(gp_name, year)
    now = datetime.now(timezone.utc)

    cached = _CACHE.get(key)
    if cached is not None:
        ts, ctx = cached
        if (now - ts) <= timedelta(seconds=CACHE_TTL_SECONDS):
            return ctx

    ctx = _fetch_from_claude(gp_name, year)
    _CACHE[key] = (now, ctx)
    return ctx


