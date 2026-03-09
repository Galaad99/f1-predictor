from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, TypeAlias, Union

import fastf1
import pandas as pd


SessionType: TypeAlias = Literal["R", "Q", "S", "FP1", "FP2", "FP3"]
DriverId: TypeAlias = Union[str, int]
CircuitKey: TypeAlias = str


_CACHE_ENABLED: bool = False


def _default_cache_dir() -> Path:
    """
    Retourne le répertoire de cache FastF1 par défaut.

    Par convention : `<racine_projet>/f1_predictor/data/cache`.
    """
    return Path(__file__).resolve().parent / "cache"


def enable_fastf1_cache(cache_dir: Path | None = None) -> Path:
    """
    Active le cache FastF1 si nécessaire et retourne le chemin utilisé.

    Parameters
    ----------
    cache_dir:
        Répertoire à utiliser pour le cache. Si None, utilise le répertoire
        par défaut retourné par `_default_cache_dir`.

    Returns
    -------
    Path
        Chemin du répertoire de cache effectivement utilisé.
    """
    global _CACHE_ENABLED

    if cache_dir is None:
        cache_dir = _default_cache_dir()

    cache_dir.mkdir(parents=True, exist_ok=True)

    if not _CACHE_ENABLED:
        fastf1.Cache.enable_cache(str(cache_dir))
        _CACHE_ENABLED = True

    return cache_dir


@dataclass(slots=True)
class SessionIdentifier:
    """Identifie une session FastF1 de manière typée."""

    year: int
    gp_name: str
    session_type: SessionType


def _get_loaded_session(identifier: SessionIdentifier) -> fastf1.core.Session:
    """
    Récupère et charge une session FastF1 à partir d'un identifiant typé.

    Parameters
    ----------
    identifier:
        Année, nom du Grand Prix et type de session.

    Returns
    -------
    fastf1.core.Session
        Session FastF1 déjà chargée.
    """
    enable_fastf1_cache()
    session = fastf1.get_session(
        identifier.year,
        identifier.gp_name,
        identifier.session_type,
    )
    session.load()
    return session


def get_session_results(
    year: int,
    gp_name: str,
    session_type: SessionType,
) -> pd.DataFrame:
    """
    Récupère les résultats officiels d'une session (course, qualifs, sprint, essais).

    Parameters
    ----------
    year:
        Année du championnat (ex. 2024).
    gp_name:
        Nom du Grand Prix tel qu'attendu par FastF1
        (ex. \"Monaco\", \"Bahrain\", \"Spanish Grand Prix\").
    session_type:
        Type de session FastF1 :
        - \"R\" : course
        - \"Q\" : qualifications
        - \"S\" : sprint
        - \"FP1\", \"FP2\", \"FP3\" : essais libres.

    Returns
    -------
    pandas.DataFrame
        DataFrame des résultats de la session. Colonnes typiques :
        \"DriverNumber\", \"Abbreviation\", \"TeamName\", \"Position\",
        \"GridPosition\", \"Status\", \"Points\", etc.
    """
    session = _get_loaded_session(
        SessionIdentifier(year=year, gp_name=gp_name, session_type=session_type)
    )

    results = session.results
    if results is None:
        # Fallback minimal si FastF1 ne fournit pas de résultats structurés
        laps = session.laps
        if laps.empty:
            return pd.DataFrame()

        grouped = (
            laps.sort_values("LapNumber")
            .groupby("DriverNumber")
            .tail(1)
            .reset_index(drop=True)
        )
        return grouped

    return results.reset_index(drop=True)


def _driver_mask(results: pd.DataFrame, driver_id: DriverId) -> pd.Series:
    """
    Construit un masque booléen pour sélectionner un pilote dans un DataFrame de résultats.

    La fonction accepte :
    - un numéro de voiture (int ou str de chiffres) -> colonne \"DriverNumber\"
    - un code pilote (ex. \"VER\", \"LEC\") -> colonne \"Abbreviation\".
    """
    driver_str = str(driver_id).strip()

    if driver_str.isdigit():
        return results["DriverNumber"].astype(str) == driver_str

    return results["Abbreviation"].str.upper() == driver_str.upper()


def get_driver_circuit_history(
    driver_id: DriverId,
    circuit_key: CircuitKey,
    n_years: int = 3,
) -> pd.DataFrame:
    """
    Récupère l'historique de performance d'un pilote sur un circuit donné
    sur les `n_years` dernières saisons.

    La clé de circuit (`circuit_key`) est interprétée de manière souple :
    - égalité stricte avec `EventName` (ex. \"Monaco Grand Prix\")
    - égalité stricte avec `OfficialEventName`
    - égalité stricte avec `Location` (ex. \"Monaco\").

    Les résultats retournés sont actuellement ceux de la course (session \"R\").

    Parameters
    ----------
    driver_id:
        Identifiant du pilote :
        - numéro de voiture (int ou str de chiffres), ou
        - code pilote (ex. \"VER\", \"HAM\", \"LEC\").
    circuit_key:
        Nom/clé de circuit tel qu'apparaissant dans le calendrier FastF1
        (\"EventName\", \"OfficialEventName\" ou \"Location\").
    n_years:
        Nombre de saisons en arrière à considérer (par défaut 3).

    Returns
    -------
    pandas.DataFrame
        Historique des résultats de course du pilote sur ce circuit.
        Colonnes typiques : \"Year\", \"EventName\", \"DriverNumber\",
        \"Abbreviation\", \"TeamName\", \"Position\", etc.
        DataFrame vide si aucun résultat n'est trouvé.
    """
    enable_fastf1_cache()

    current_year = datetime.utcnow().year
    start_year = max(current_year - n_years + 1, 1950)

    history_frames: list[pd.DataFrame] = []

    for year in range(current_year, start_year - 1, -1):
        schedule = fastf1.get_event_schedule(year, include_testing=False)

        mask = (
            (schedule["EventName"] == circuit_key)
            | (schedule["OfficialEventName"] == circuit_key)
            | (schedule["Location"] == circuit_key)
        )

        matching_events = schedule[mask]
        if matching_events.empty:
            continue

        for _, event in matching_events.iterrows():
            session = fastf1.get_session(year, event["EventName"], "R")
            session.load()

            results = session.results
            if results is None or results.empty:
                continue

            mask_driver = _driver_mask(results, driver_id)
            if not mask_driver.any():
                continue

            driver_results = results.loc[mask_driver].copy()
            driver_results["Year"] = year
            driver_results["EventName"] = event["EventName"]
            history_frames.append(driver_results.reset_index(drop=True))

    if not history_frames:
        return pd.DataFrame()

    return pd.concat(history_frames, ignore_index=True)


def get_quali_pace(
    year: int,
    gp_name: str,
) -> pd.DataFrame:
    """
    Calcule la \"quali pace\" par pilote pour un Grand Prix donné.

    Pour chaque pilote, on retient :
    - son meilleur chrono en qualifications
    - l'écart en secondes par rapport au meilleur tour absolu.

    Parameters
    ----------
    year:
        Année du championnat (ex. 2024).
    gp_name:
        Nom du Grand Prix tel qu'attendu par FastF1
        (ex. \"Monaco\", \"Bahrain\", \"Spanish Grand Prix\").

    Returns
    -------
    pandas.DataFrame
        DataFrame avec une ligne par pilote et les colonnes principales :
        - \"driver_number\" : numéro de voiture
        - \"Abbreviation\" : code pilote (VER, LEC, ...)
        - \"Driver\" : nom du pilote
        - \"Team\" : équipe
        - \"BestLapTime\" : meilleur tour en timedelta
        - \"BestLapTimeSeconds\" : meilleur tour en secondes (float)
        - \"DeltaToPaceSeconds\" : écart au meilleur temps absolu (>= 0).
    """
    session = _get_loaded_session(
        SessionIdentifier(year=year, gp_name=gp_name, session_type="Q")
    )

    laps = session.laps
    if laps.empty:
        return pd.DataFrame()

    # On filtre les tours rapides sans arrêt au stand
    quick_laps = laps.pick_quicklaps().pick_wo_box()
    if quick_laps.empty:
        quick_laps = laps

    best_laps = (
        quick_laps.groupby("DriverNumber")["LapTime"]
        .min()
        .to_frame(name="BestLapTime")
    )

    best_laps["BestLapTimeSeconds"] = best_laps["BestLapTime"].dt.total_seconds()
    best_laps["DeltaToPaceSeconds"] = (
        best_laps["BestLapTimeSeconds"] - best_laps["BestLapTimeSeconds"].min()
    )

    # Infos pilotes (nom, code, équipe)
    info_cols = ["Driver", "Abbreviation", "Team"]
    info = (
        quick_laps.drop_duplicates("DriverNumber")
        .set_index("DriverNumber")[info_cols]
        .copy()
    )

    quali_pace = info.join(best_laps)
    quali_pace = quali_pace.sort_values("BestLapTimeSeconds").reset_index()
    quali_pace = quali_pace.rename(columns={"DriverNumber": "driver_number"})

    return quali_pace

