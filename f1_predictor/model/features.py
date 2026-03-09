from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, TypedDict, Union

import fastf1
import numpy as np
import pandas as pd

from ..data.fastf1_loader import (
    DriverId,
    enable_fastf1_cache,
    get_driver_circuit_history,
    get_quali_pace,
    get_session_results,
)


class DriverFeatures(TypedDict):
    """
    Ensemble de features agrégées pour un pilote sur un Grand Prix donné.

    Les valeurs sont au format suivant :
    - features de type \"score\" : float entre 0 et 1
    - deltas temps (qualifications / course / écart équipier) : float en secondes

    Keys
    ----
    quali_position : float
        Position de qualification (1 = pole).
    quali_gap_to_pole : float
        Écart au poleman en secondes (>= 0).
    avg_race_pace_delta : float
        Écart moyen de rythme de course (en secondes) sur les 10
        derniers tours propres, par rapport à la médiane du plateau.
        Valeur > 0 => plus lent que la médiane, < 0 => plus rapide.
    circuit_win_rate : float
        Taux de victoire sur ce circuit sur les 3 dernières années (0-1).
    circuit_podium_rate : float
        Taux de podium sur ce circuit sur les 3 dernières années (0-1).
    recent_form_score : float
        Score de forme récente basé sur les 5 dernières courses (0-1).
    dnf_rate : float
        Taux d'abandon sur les 12 derniers mois (0-1).
    team_quali_delta : float
        Écart de rythme en qualifications par rapport au coéquipier,
        en secondes (positif => plus rapide que le coéquipier).
    data_completeness : float
        Proportion de features non manquantes pour ce pilote (0-1).

    Exemple
    -------
    >>> from f1_predictor.model.features import build_driver_features
    >>> feats = build_driver_features("VER", 2024, "Monaco")
    >>> round(feats["circuit_win_rate"], 2)
    0.67
    """

    quali_position: float
    quali_gap_to_pole: float
    avg_race_pace_delta: float
    circuit_win_rate: float
    circuit_podium_rate: float
    recent_form_score: float
    dnf_rate: float
    team_quali_delta: float
    data_completeness: float


@dataclass(slots=True)
class _DriverContext:
    """Contexte interne pour identifier un pilote dans les différentes sources."""

    driver_id: DriverId
    driver_number: Optional[int]
    abbreviation: Optional[str]
    team: Optional[str]


def _find_driver_in_quali(
    quali_pace: pd.DataFrame,
    driver_id: DriverId,
) -> Optional[_DriverContext]:
    """
    Retrouve un pilote dans le DataFrame de quali pace.

    On matche d'abord sur le numéro de voiture si `driver_id` est numérique,
    sinon sur le code pilote (colonne `Abbreviation`).
    """
    driver_str = str(driver_id).strip()

    row: Optional[pd.Series] = None
    if driver_str.isdigit():
        mask = quali_pace["driver_number"].astype(str) == driver_str
        if mask.any():
            row = quali_pace.loc[mask].iloc[0]
    else:
        mask = quali_pace["Abbreviation"].str.upper() == driver_str.upper()
        if mask.any():
            row = quali_pace.loc[mask].iloc[0]

    if row is None:
        return None

    return _DriverContext(
        driver_id=driver_id,
        driver_number=int(row["driver_number"]),
        abbreviation=str(row["Abbreviation"]),
        team=str(row["Team"]),
    )


def _resolve_circuit_key(year: int, gp_name: str) -> str:
    """
    Détermine une clé de circuit stable à partir du calendrier FastF1.

    On privilégie le champ `Location` pour représenter le circuit, ce qui
    permet d'agréger les éditions successives d'un même GP.
    """
    enable_fastf1_cache()
    schedule = fastf1.get_event_schedule(year, include_testing=False)

    mask = (schedule["EventName"] == gp_name) | (
        schedule["OfficialEventName"] == gp_name
    )
    event = schedule.loc[mask]
    if event.empty:
        # Fallback : on réutilise simplement le nom passé
        return gp_name

    return str(event.iloc[0]["Location"])


def _compute_race_pace_deltas(
    year: int,
    gp_name: str,
) -> Dict[int, float]:
    """
    Calcule, pour chaque pilote, l'écart de rythme de course moyen
    par rapport à la médiane du plateau (en secondes).

    L'écart est calculé sur les 10 derniers tours propres (sans arrêt au
    stand) et hors périodes de Safety Car / VSC.
    """
    enable_fastf1_cache()
    session = fastf1.get_session(year, gp_name, "R")
    session.load()

    laps = session.laps
    if laps.empty:
        return {}

    # Tours sans arrêt au stand
    clean_laps = laps.pick_wo_box()

    # Exclusion des périodes SC/VSC via TrackStatus
    # Codes courants : 1=vert, 2=jaune, 4=SC, 5=VSC
    status = clean_laps["TrackStatus"].fillna("1").astype(str)
    mask_sc = status.str.contains("4") | status.str.contains("5")
    clean_laps = clean_laps.loc[~mask_sc]

    if clean_laps.empty:
        return {}

    # Derniers 10 tours propres par pilote
    mean_paces: Dict[int, float] = {}
    for driver_number, group in clean_laps.groupby("DriverNumber"):
        group_sorted = group.sort_values("LapNumber").tail(10)
        if group_sorted.empty:
            continue
        secs = group_sorted["LapTime"].dt.total_seconds()
        mean_pace = float(secs.mean())
        mean_paces[int(driver_number)] = mean_pace

    if not mean_paces:
        return {}

    median_pace = float(np.median(list(mean_paces.values())))
    deltas: Dict[int, float] = {
        dn: mean_pace - median_pace for dn, mean_pace in mean_paces.items()
    }
    return deltas


def _compute_recent_form_score(
    driver_abbr: str,
    ref_event_date: datetime,
    ref_year: int,
    n_races: int = 5,
) -> float:
    """
    Calcule un score de forme récente sur les `n_races` dernières courses.

    Le score est basé sur la moyenne des positions finales, normalisée
    entre 0 et 1 (1 = meilleure forme, ~P1, 0 = très mauvaise forme, ~P20).
    """
    enable_fastf1_cache()

    # On regarde l'année de référence et l'année précédente
    years = [ref_year, ref_year - 1]

    events: List[tuple[datetime, int, str]] = []
    for year in years:
        if year < 1950:
            continue
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, row in schedule.iterrows():
            event_date = row["EventDate"]
            if not isinstance(event_date, datetime):
                event_date = pd.to_datetime(event_date).to_pydatetime()
            if event_date >= ref_event_date:
                continue
            events.append((event_date, year, str(row["EventName"])))

    if not events:
        return float("nan")

    # Tri du plus récent au plus ancien
    events.sort(key=lambda x: x[0], reverse=True)
    events = events[:n_races]

    positions: List[float] = []
    for _, year, event_name in events:
        results = get_session_results(year, event_name, "R")
        if results.empty or "Abbreviation" not in results.columns:
            continue

        mask = results["Abbreviation"].str.upper() == driver_abbr.upper()
        if not mask.any():
            continue

        pos = results.loc[mask, "Position"].astype(float).iloc[0]
        positions.append(float(pos))

    if not positions:
        return float("nan")

    avg_pos = float(np.mean(positions))

    # Normalisation : 1 -> P1, 0 -> ~P20
    max_grid = 20.0
    score = 1.0 - (avg_pos - 1.0) / (max_grid - 1.0)
    return float(np.clip(score, 0.0, 1.0))


def _compute_dnf_rate(
    driver_abbr: str,
    ref_event_date: datetime,
    ref_year: int,
    months: int = 12,
) -> float:
    """
    Calcule le taux d'abandon sur une fenêtre glissante de `months` mois.
    """
    enable_fastf1_cache()

    window_start = ref_event_date - timedelta(days=30 * months)

    years = list(
        range(window_start.year, ref_event_date.year + 1)
    )  # typiquement 1-2 années

    total_races = 0
    dnf_count = 0

    for year in years:
        if year < 1950:
            continue
        schedule = fastf1.get_event_schedule(year, include_testing=False)

        for _, row in schedule.iterrows():
            event_date = row["EventDate"]
            if not isinstance(event_date, datetime):
                event_date = pd.to_datetime(event_date).to_pydatetime()

            if not (window_start <= event_date < ref_event_date):
                continue

            results = get_session_results(year, row["EventName"], "R")
            if results.empty or "Abbreviation" not in results.columns:
                continue

            mask = results["Abbreviation"].str.upper() == driver_abbr.upper()
            if not mask.any():
                continue

            total_races += 1
            status_series = results.loc[mask, "Status"]
            if status_series.empty:
                continue

            status = str(status_series.iloc[0])
            if "Finished" not in status:
                dnf_count += 1

    if total_races == 0:
        return float("nan")

    return float(dnf_count / total_races)


def _compute_team_quali_deltas(
    quali_pace: pd.DataFrame,
) -> Dict[int, float]:
    """
    Calcule l'écart de quali par pilote par rapport à son coéquipier.

    Retourne un mapping {driver_number -> delta_seconds}, où
    delta_seconds = temps_coequipier - temps_pilote.
    """
    deltas: Dict[int, float] = {}

    for team_name, group in quali_pace.groupby("Team"):
        if len(group) < 2:
            # Pas de coéquipier identifié
            continue

        # On indexe par driver_number pour facilité
        for idx, row in group.iterrows():
            driver_number = int(row["driver_number"])
            driver_time = float(row["BestLapTimeSeconds"])

            teammates = group[group["driver_number"] != row["driver_number"]]
            if teammates.empty:
                continue

            teammate_time = float(teammates["BestLapTimeSeconds"].min())
            delta = teammate_time - driver_time
            deltas[driver_number] = delta

    return deltas


def build_driver_features(
    driver_id: DriverId,
    year: int,
    gp_name: str,
) -> DriverFeatures:
    """
    Construit un dictionnaire de features pour un pilote donné.

    Parameters
    ----------
    driver_id:
        Identifiant du pilote (numéro de voiture ou code type \"VER\").
    year:
        Année du championnat (ex. 2024).
    gp_name:
        Nom du Grand Prix (comme pour FastF1, ex. \"Monaco\").

    Returns
    -------
    DriverFeatures
        Dictionnaire typé de features avec des valeurs float
        (voir `DriverFeatures` pour le détail des champs).

    Exemple
    -------
    >>> from f1_predictor.model.features import build_driver_features
    >>> feats = build_driver_features("VER", 2024, "Monaco")
    >>> feats["quali_position"]  # position en qualifications
    1.0
    """
    enable_fastf1_cache()

    quali_pace = get_quali_pace(year, gp_name)

    # Initialisation à NaN
    quali_position = float("nan")
    quali_gap_to_pole = float("nan")
    avg_race_pace_delta = float("nan")
    circuit_win_rate = float("nan")
    circuit_podium_rate = float("nan")
    recent_form_score = float("nan")
    dnf_rate = float("nan")
    team_quali_delta = float("nan")

    driver_ctx: Optional[_DriverContext] = None
    team_deltas: Dict[int, float] = {}
    race_pace_deltas: Dict[int, float] = {}

    if not quali_pace.empty:
        driver_ctx = _find_driver_in_quali(quali_pace, driver_id)

        # Position de quali et écart à la pole
        if driver_ctx is not None:
            # Le DataFrame est déjà trié par temps croissant
            quali_pace = quali_pace.reset_index(drop=True)
            quals_with_pos = quali_pace.reset_index().rename(
                columns={"index": "quali_pos"}
            )
            quals_with_pos["quali_pos"] += 1  # 1-based

            mask = (
                (quals_with_pos["driver_number"] == driver_ctx.driver_number)
                | (
                    quals_with_pos["Abbreviation"].str.upper()
                    == str(driver_ctx.abbreviation).upper()
                )
            )
            if mask.any():
                row = quals_with_pos.loc[mask].iloc[0]
                quali_position = float(row["quali_pos"])
                quali_gap_to_pole = float(row["DeltaToPaceSeconds"])

        # Écart à l'équipier
        team_deltas = _compute_team_quali_deltas(quali_pace)

    # Rythme de course moyen (delta vs médiane du plateau)
    race_pace_deltas = _compute_race_pace_deltas(year, gp_name)

    # Métadonnées d'événement (pour forme récente, DNF rate, etc.)
    enable_fastf1_cache()
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    mask_evt = (schedule["EventName"] == gp_name) | (
        schedule["OfficialEventName"] == gp_name
    )
    evt_row = schedule.loc[mask_evt].iloc[0] if mask_evt.any() else None

    event_date: Optional[datetime] = None
    if evt_row is not None:
        event_date_val = evt_row["EventDate"]
        event_date = (
            event_date_val
            if isinstance(event_date_val, datetime)
            else pd.to_datetime(event_date_val).to_pydatetime()
        )

    # Circuit win/podium rate
    circuit_key = _resolve_circuit_key(year, gp_name)
    circuit_history = get_driver_circuit_history(driver_id, circuit_key, n_years=3)
    if not circuit_history.empty and "Position" in circuit_history.columns:
        total_races = len(circuit_history)
        pos = circuit_history["Position"].astype(float)
        wins = (pos == 1.0).sum()
        podiums = (pos <= 3.0).sum()
        if total_races > 0:
            circuit_win_rate = float(wins / total_races)
            circuit_podium_rate = float(podiums / total_races)

    # Recent form + DNF rate
    if driver_ctx is not None and driver_ctx.abbreviation and event_date is not None:
        recent_form_score = _compute_recent_form_score(
            driver_ctx.abbreviation, event_date, year, n_races=5
        )
        dnf_rate = _compute_dnf_rate(
            driver_ctx.abbreviation, event_date, year, months=12
        )

    # Team quali delta (en secondes, positif => plus rapide)
    if driver_ctx is not None and driver_ctx.driver_number is not None:
        team_quali_delta = float(
            team_deltas.get(int(driver_ctx.driver_number), float("nan"))
        )

    # Rythme de course delta (en secondes)
    if driver_ctx is not None and driver_ctx.driver_number is not None:
        avg_race_pace_delta = float(
            race_pace_deltas.get(int(driver_ctx.driver_number), float("nan"))
        )

    # Calcul du data_completeness
    feature_values = [
        quali_position,
        quali_gap_to_pole,
        avg_race_pace_delta,
        circuit_win_rate,
        circuit_podium_rate,
        recent_form_score,
        dnf_rate,
        team_quali_delta,
    ]
    available_count = sum(
        1 for v in feature_values if not (isinstance(v, float) and np.isnan(v))
    )
    data_completeness = float(available_count / len(feature_values))

    return DriverFeatures(
        quali_position=float(quali_position),
        quali_gap_to_pole=float(quali_gap_to_pole),
        avg_race_pace_delta=float(avg_race_pace_delta),
        circuit_win_rate=float(circuit_win_rate),
        circuit_podium_rate=float(circuit_podium_rate),
        recent_form_score=float(recent_form_score),
        dnf_rate=float(dnf_rate),
        team_quali_delta=float(team_quali_delta),
        data_completeness=float(data_completeness),
    )


def build_race_features(
    year: int,
    gp_name: str,
) -> pd.DataFrame:
    """
    Construit un DataFrame de features avec une ligne par pilote.

    Les colonnes incluent :
    - `driver_id` : code pilote (Abbreviation)
    - `team_id` : nom de l'équipe (TeamName)
    - toutes les colonnes de `DriverFeatures`

    Parameters
    ----------
    year:
        Année du championnat (ex. 2024).
    gp_name:
        Nom du Grand Prix (comme pour FastF1, ex. \"Monaco\").

    Returns
    -------
    pandas.DataFrame
        DataFrame avec une ligne par pilote et toutes les features
        nécessaires pour le modèle.

    Exemple
    -------
    >>> from f1_predictor.model.features import build_race_features
    >>> df = build_race_features(2024, "Monaco")
    >>> df.columns  # doctest: +ELLIPSIS
    Index([... 'driver_id', 'team_id', 'quali_position', ...], dtype='object')
    """
    enable_fastf1_cache()

    # On part des résultats de course pour lister les pilotes engagés
    race_results = get_session_results(year, gp_name, "R")
    if race_results.empty:
        return pd.DataFrame()

    if "Abbreviation" not in race_results.columns or "TeamName" not in race_results.columns:
        # Format inattendu des résultats
        return pd.DataFrame()

    rows: List[Dict[str, Union[str, float]]] = []

    for _, row in race_results.iterrows():
        driver_abbr = str(row["Abbreviation"])
        team_name = str(row["TeamName"])

        feats = build_driver_features(driver_abbr, year, gp_name)
        feature_row: Dict[str, Union[str, float]] = {
            "driver_id": driver_abbr,
            "team_id": team_name,
        }
        feature_row.update(feats)
        rows.append(feature_row)

    df = pd.DataFrame(rows)
    return df

