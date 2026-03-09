from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
import pandas as pd

import fastf1

from .fastf1_loader import enable_fastf1_cache, get_session_results

logger = logging.getLogger(__name__)


OPEN_METEO_URL: str = "https://api.open-meteo.com/v1/forecast"

# Fenêtre autour de l'heure de départ de la course (en heures)
RACE_WINDOW_BEFORE_HOURS: int = 1
RACE_WINDOW_AFTER_HOURS: int = 2

# Cache météo (clé = (circuit_name_normalisé, race_iso))
_WEATHER_CACHE: Dict[Tuple[str, str], Tuple[datetime, "WeatherData"]] = {}
WEATHER_CACHE_TTL_SECONDS: int = 3600

# Cache des scores de performance sous la pluie
_WET_PERF_CACHE: Tuple[datetime, Dict[str, float]] | None = None
WET_PERF_CACHE_TTL_SECONDS: int = 7 * 24 * 3600  # 7 jours


# Coordonnées approximatives de quelques circuits (à compléter)
CIRCUIT_COORDINATES: Dict[str, Tuple[float, float]] = {
    "Monaco": (43.7347, 7.4206),
    "Silverstone": (52.0786, -1.0169),
    "Monza": (45.6156, 9.2811),
    "Spa": (50.4372, 5.9714),
    "Suzuka": (34.8431, 136.5419),
    "Interlagos": ( -23.7010, -46.6979),
    "Bahrain": (26.0325, 50.5106),
    "Jeddah": (21.6319, 39.1044),
    "Melbourne": (-37.8497, 144.9680),
    "Imola": (44.3439, 11.7167),
    "Barcelona": (41.5700, 2.2611),
    "Red Bull Ring": (47.2197, 14.7647),
    "Zandvoort": (52.3889, 4.5406),
    "Las Vegas": (36.1147, -115.1728),
    "Austin": (30.1328, -97.6411),
    "Mexico City": (19.4042, -99.0921),
    "Yas Marina": (24.4672, 54.6031),
}


@dataclass(slots=True)
class WeatherData:
    """
    Données météo agrégées pour la fenêtre de course.

    Attributes
    ----------
    temperature_c:
        Température moyenne en °C sur la fenêtre autour de la course.
    precipitation_mm:
        Précipitations totales (mm) sur la fenêtre de course.
    wind_speed_kmh:
        Vitesse moyenne du vent (km/h).
    is_wet_race:
        True si `precipitation_mm > 0.5`.
    uncertainty_score:
        Score d'incertitude (0-1) basé sur la probabilité de précipitation.
    """

    temperature_c: float
    precipitation_mm: float
    wind_speed_kmh: float
    is_wet_race: bool
    uncertainty_score: float


def _normalize_circuit_key(circuit_name: str) -> str:
    return circuit_name.strip().lower()


def _get_coordinates(circuit_name: str) -> Tuple[float, float] | None:
    if circuit_name in CIRCUIT_COORDINATES:
        return CIRCUIT_COORDINATES[circuit_name]
    key_lower = _normalize_circuit_key(circuit_name)
    for name, coords in CIRCUIT_COORDINATES.items():
        if _normalize_circuit_key(name) == key_lower:
            return coords
    return None


def _fetch_open_meteo(
    latitude: float,
    longitude: float,
    race_datetime: datetime,
) -> Dict[str, Any] | None:
    """
    Appelle l'API Open-Meteo pour récupérer les prévisions horaires.
    """
    # On travaille en UTC
    if race_datetime.tzinfo is None:
        race_dt_utc = race_datetime.replace(tzinfo=timezone.utc)
    else:
        race_dt_utc = race_datetime.astimezone(timezone.utc)

    date_str = race_dt_utc.date().isoformat()

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "temperature_2m,precipitation,windspeed_10m,precipitation_probability",
        "start_date": date_str,
        "end_date": date_str,
        "timezone": "UTC",
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as exc:
        logger.warning("Erreur HTTP Open-Meteo pour %s,%s: %s", latitude, longitude, exc)
        return None


def get_race_weather(circuit_name: str, race_datetime: datetime) -> WeatherData:
    """
    Récupère les prévisions météo autour de l'heure de course pour un circuit donné.

    Parameters
    ----------
    circuit_name:
        Nom du circuit (ex. "Monaco", "Silverstone").
    race_datetime:
        Date/heure de départ de la course (naïve ou avec timezone).

    Returns
    -------
    WeatherData
        Objet agrégé contenant température, précipitations, vent et incertitude.
    """
    coords = _get_coordinates(circuit_name)
    if coords is None:
        logger.warning("Coordonnées inconnues pour le circuit: %s", circuit_name)
        # Fallback : course sèche par défaut, forte incertitude
        return WeatherData(
            temperature_c=float("nan"),
            precipitation_mm=0.0,
            wind_speed_kmh=float("nan"),
            is_wet_race=False,
            uncertainty_score=1.0,
        )

    lat, lon = coords

    if race_datetime.tzinfo is None:
        race_dt_utc = race_datetime.replace(tzinfo=timezone.utc)
    else:
        race_dt_utc = race_datetime.astimezone(timezone.utc)

    race_iso = race_dt_utc.isoformat()
    cache_key = (_normalize_circuit_key(circuit_name), race_iso)

    now = datetime.now(timezone.utc)
    cached = _WEATHER_CACHE.get(cache_key)
    if cached is not None:
        ts, data = cached
        if (now - ts) <= timedelta(seconds=WEATHER_CACHE_TTL_SECONDS):
            return data

    raw = _fetch_open_meteo(lat, lon, race_dt_utc)
    if not raw or "hourly" not in raw:
        logger.warning("Aucune donnée météo récupérée pour %s", circuit_name)
        data = WeatherData(
            temperature_c=float("nan"),
            precipitation_mm=0.0,
            wind_speed_kmh=float("nan"),
            is_wet_race=False,
            uncertainty_score=1.0,
        )
        _WEATHER_CACHE[cache_key] = (now, data)
        return data

    hourly = raw["hourly"]
    times = hourly.get("time", [])
    temps = hourly.get("temperature_2m", [])
    precs = hourly.get("precipitation", [])
    winds = hourly.get("windspeed_10m", [])
    probs = hourly.get("precipitation_probability", [])

    if not times:
        data = WeatherData(
            temperature_c=float("nan"),
            precipitation_mm=0.0,
            wind_speed_kmh=float("nan"),
            is_wet_race=False,
            uncertainty_score=1.0,
        )
        _WEATHER_CACHE[cache_key] = (now, data)
        return data

    # Sélection de la fenêtre autour de la course
    window_start = race_dt_utc - timedelta(hours=RACE_WINDOW_BEFORE_HOURS)
    window_end = race_dt_utc + timedelta(hours=RACE_WINDOW_AFTER_HOURS)

    sel_temps: List[float] = []
    sel_precs: List[float] = []
    sel_winds: List[float] = []
    sel_probs: List[float] = []

    for t_str, temp, pr, ws, pp in zip(
        times,
        temps or [],
        precs or [],
        winds or [],
        probs or [],
    ):
        try:
            t_dt = datetime.fromisoformat(t_str.replace("Z", "+00:00"))
        except ValueError:
            continue
        if not (window_start <= t_dt <= window_end):
            continue
        sel_temps.append(float(temp))
        sel_precs.append(float(pr))
        sel_winds.append(float(ws))
        sel_probs.append(float(pp))

    if not sel_temps:
        # Si aucune heure ne match la fenêtre, on agrège tout sur la journée
        sel_temps = [float(x) for x in temps]
        sel_precs = [float(x) for x in precs]
        sel_winds = [float(x) for x in winds]
        sel_probs = [float(x) for x in probs] if probs else []

    temperature_c = float(np.mean(sel_temps)) if sel_temps else float("nan")
    precipitation_mm = float(np.sum(sel_precs)) if sel_precs else 0.0
    wind_speed_kmh = float(np.mean(sel_winds)) if sel_winds else float("nan")

    is_wet_race = precipitation_mm > 0.5

    uncertainty_score = 1.0
    if sel_probs:
        probs01 = np.clip(np.array(sel_probs, dtype=float) / 100.0, 0.0, 1.0)
        mean_p = float(probs01.mean())
        # Incertitude maximale quand la probabilité tourne autour de 0.5
        uncertainty_score = float(1.0 - abs(mean_p - 0.5) * 2.0)
        uncertainty_score = float(np.clip(uncertainty_score, 0.0, 1.0))

    data = WeatherData(
        temperature_c=temperature_c,
        precipitation_mm=precipitation_mm,
        wind_speed_kmh=wind_speed_kmh,
        is_wet_race=is_wet_race,
        uncertainty_score=uncertainty_score,
    )
    _WEATHER_CACHE[cache_key] = (now, data)
    return data


def _compute_wet_performance_scores(n_years: int = 3) -> Dict[str, float]:
    """
    Calcule un score de performance relative sous la pluie par pilote.

    Le score est défini comme :
        wet_performance_score = position_moyenne_mouillé / position_moyenne_sec

    - < 1 : pilote en moyenne meilleur sous la pluie que sur le sec
    - ~1 : performances similaires
    - > 1 : moins bon sous la pluie
    """
    now = datetime.now(timezone.utc)
    global _WET_PERF_CACHE

    if _WET_PERF_CACHE is not None:
        ts, scores = _WET_PERF_CACHE
        if (now - ts) <= timedelta(seconds=WET_PERF_CACHE_TTL_SECONDS):
            return scores

    enable_fastf1_cache()

    current_year = now.year
    start_year = max(current_year - n_years + 1, 2010)

    wet_positions: Dict[str, List[float]] = {}
    dry_positions: Dict[str, List[float]] = {}

    for year in range(current_year, start_year - 1, -1):
        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
        except Exception as exc:  # pragma: no cover - garde-fou
            logger.warning("Impossible de récupérer le calendrier FastF1 %s: %s", year, exc)
            continue

        for _, event in schedule.iterrows():
            ev_name = str(event["EventName"])
            try:
                session = fastf1.get_session(year, ev_name, "R")
                session.load()
            except Exception as exc:  # pragma: no cover
                logger.warning("Impossible de charger la course %s %s: %s", year, ev_name, exc)
                continue

            weather = getattr(session, "weather_data", None)
            is_wet = False
            if weather is not None and not weather.empty and "Rainfall" in weather.columns:
                try:
                    is_wet = bool(weather["Rainfall"].max() > 0.0)
                except Exception:
                    is_wet = False

            results = get_session_results(year, ev_name, "R")
            if results.empty or "Abbreviation" not in results.columns or "Position" not in results.columns:
                continue

            for _, row in results.iterrows():
                abbr = str(row["Abbreviation"])
                try:
                    pos = float(row["Position"])
                except (TypeError, ValueError):
                    continue

                if is_wet:
                    wet_positions.setdefault(abbr, []).append(pos)
                else:
                    dry_positions.setdefault(abbr, []).append(pos)

    scores: Dict[str, float] = {}
    all_drivers = set(wet_positions.keys()) | set(dry_positions.keys())
    for drv in all_drivers:
        wet_list = wet_positions.get(drv, [])
        dry_list = dry_positions.get(drv, [])
        if not wet_list or not dry_list:
            continue
        wet_mean = float(np.mean(wet_list))
        dry_mean = float(np.mean(dry_list))
        if dry_mean <= 0:
            continue
        score = wet_mean / dry_mean
        # On clip les valeurs extrêmes pour éviter les outliers
        scores[drv] = float(np.clip(score, 0.5, 1.5))

    _WET_PERF_CACHE = (now, scores)
    return scores


def compute_weather_adjustment(weather: WeatherData) -> Dict[str, float]:
    """
    Retourne des multiplicateurs par pilote basés sur leur performance
    historique sous la pluie si la course s'annonce humide.

    Si `weather.is_wet_race` est False, aucun ajustement n'est appliqué
    et un dict vide est retourné.

    Pour une course humide :
    - on calcule un multiplicateur par pilote à partir de
      `wet_performance_score` :

        wet_perf = position_mouillé / position_sec
        advantage = 1 - wet_perf      # positif si pilote meilleur sous la pluie
        multiplier = 1 + 0.5 * advantage

      Ce qui donne typiquement :
      - wet_perf = 0.8  -> multiplier ≈ 1.10
      - wet_perf = 1.2  -> multiplier ≈ 0.90
    """
    if not weather.is_wet_race:
        return {}

    wet_scores = _compute_wet_performance_scores()
    if not wet_scores:
        return {}

    adjustments: Dict[str, float] = {}
    for driver, wet_perf in wet_scores.items():
        # wet_perf est déjà borné [0.5, 1.5]
        advantage = 1.0 - float(wet_perf)
        multiplier = 1.0 + 0.5 * advantage
        multiplier = float(np.clip(multiplier, 0.8, 1.2))
        adjustments[driver] = multiplier

    return adjustments


