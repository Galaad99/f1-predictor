from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import re
import time
from typing import Any, Dict, List, Tuple

import httpx
import pandas as pd
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


FIA_DOCS_URL: str = (
    "https://www.fia.com/documents/championships/fia-formula-one-world-championship"
)
F1_NEWS_URL: str = "https://www.formula1.com/en/latest/all"

SCRAPE_TTL_SECONDS: int = 1800  # 30 minutes
REQUEST_DELAY_SECONDS: float = 2.0


_last_request_time: float = 0.0


async def _sleep_if_needed() -> None:
    """
    Respecte un délai minimal entre deux requêtes HTTP.

    Même si les fonctions publiques sont synchrones, on utilise une
    fonction asynchrone pour rester flexible dans une éventuelle
    intégration async. Ici, elle est attendue via `asyncio.run` si besoin.
    """
    global _last_request_time
    now = time.monotonic()
    elapsed = now - _last_request_time
    if elapsed < REQUEST_DELAY_SECONDS:
        time.sleep(REQUEST_DELAY_SECONDS - elapsed)
    _last_request_time = time.monotonic()


def _http_get(url: str, params: Dict[str, Any] | None = None) -> httpx.Response | None:
    """
    Effectue une requête HTTP GET en respectant le délai de 2s et
    en gérant les erreurs de manière robuste.
    """
    try:
        # Délai entre les requêtes
        _ = time.monotonic()
        global _last_request_time
        now = time.monotonic()
        elapsed = now - _last_request_time
        if elapsed < REQUEST_DELAY_SECONDS:
            time.sleep(REQUEST_DELAY_SECONDS - elapsed)
        _last_request_time = time.monotonic()

        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp
    except httpx.HTTPError as exc:
        logger.warning("Erreur HTTP lors du scraping %s: %s", url, exc)
        return None


@dataclass(slots=True)
class Penalty:
    driver_id: str
    positions_lost: int
    reason: str
    source_url: str
    confidence: float


_PENALTY_CACHE: Dict[Tuple[int, str], Tuple[datetime, List[Penalty]]] = {}
_DNF_CACHE: Dict[Tuple[int, str], Tuple[datetime, Dict[str, float]]] = {}


def _normalize_gp_key(year: int, gp_name: str) -> Tuple[int, str]:
    return int(year), gp_name.strip().lower()


def _extract_positions_from_text(text: str) -> int | None:
    """
    Essaie de détecter une pénalité en nombre de places dans un texte.
    """
    # Exemples : "5-place grid penalty", "10-place grid drop"
    patterns = [
        r"(\d+)\s*[- ]place grid penalty",
        r"(\d+)\s*[- ]place grid drop",
        r"grid penalty of\s*(\d+)\s*places",
        r"drop of\s*(\d+)\s*places",
    ]
    lower = text.lower()
    for pat in patterns:
        m = re.search(pat, lower)
        if m:
            try:
                return int(m.group(1))
            except (TypeError, ValueError):
                continue
    return None


def _extract_driver_from_text(text: str) -> str | None:
    """
    Heuristique très simple pour extraire un nom de pilote à partir d'un texte.

    Ici, on ne tente pas de mapper proprement vers l'ID officiel ; on renvoie
    plutôt une chaîne telle qu'elle apparaît dans le texte.
    """
    # On cherche des patterns "FirstName LastName" capitalisés.
    m = re.search(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b", text)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return None


def _scrape_fia_documents(year: int, gp_name: str) -> List[Penalty]:
    """
    Scrape la page des documents FIA pour récupérer des pénalités de grille.
    """
    resp = _http_get(FIA_DOCS_URL)
    if resp is None:
        return []

    penalties: List[Penalty] = []

    soup = BeautifulSoup(resp.text, "html.parser")
    links = soup.find_all("a", href=True)

    gp_key = gp_name.lower()
    year_str = str(year)

    for a in links:
        title = (a.get_text() or "").strip()
        href = a["href"]
        text_lower = title.lower()

        if year_str not in text_lower:
            continue
        if gp_key not in text_lower:
            continue

        if "grid" not in text_lower and "penalt" not in text_lower:
            continue

        positions = _extract_positions_from_text(title)
        if positions is None:
            # On essaie dans l'URL si jamais les infos y sont présentes
            positions = _extract_positions_from_text(href)

        if positions is None:
            continue

        driver = _extract_driver_from_text(title) or "UNKNOWN"

        full_url = href
        if href.startswith("/"):
            full_url = f"https://www.fia.com{href}"

        penalties.append(
            Penalty(
                driver_id=driver,
                positions_lost=positions,
                reason="grid penalty (FIA document)",
                source_url=full_url,
                confidence=1.0,
            )
        )

    return penalties


def _scrape_f1_news_for_penalties(year: int, gp_name: str) -> List[Penalty]:
    """
    Scrape la section actualités F1 pour détecter des rumeurs de pénalités.
    """
    resp = _http_get(F1_NEWS_URL)
    if resp is None:
        return []

    penalties: List[Penalty] = []

    soup = BeautifulSoup(resp.text, "html.parser")
    articles = soup.find_all("a", href=True)

    gp_key = gp_name.lower()
    year_str = str(year)

    for a in articles:
        title = (a.get_text() or "").strip()
        href = a["href"]
        text_lower = title.lower()

        if gp_key not in text_lower:
            continue

        # On autorise la saison en cours ou l'ambiguïté si non précisé
        if year_str not in text_lower and year_str not in href:
            # Pas strictement obligatoire, certaines pages n'ont pas l'année
            pass

        if "grid" not in text_lower and "penalt" not in text_lower:
            continue

        positions = _extract_positions_from_text(title)
        if positions is None:
            positions = _extract_positions_from_text(href)

        if positions is None:
            # Rumeur sans détail précis ; on ignore pour l'instant
            continue

        driver = _extract_driver_from_text(title) or "UNKNOWN"

        full_url = href
        if href.startswith("/"):
            full_url = f"https://www.formula1.com{href}"

        penalties.append(
            Penalty(
                driver_id=driver,
                positions_lost=positions,
                reason="grid penalty (rumour/news)",
                source_url=full_url,
                confidence=0.5,
            )
        )

    return penalties


def get_grid_penalties(year: int, gp_name: str) -> List[Penalty]:
    """
    Retourne la liste des pénalités de grille détectées pour un GP donné.

    Agrège :
    - les documents officiels FIA (confiance 1.0)
    - les rumeurs/annonces côté F1.com (confiance 0.5)

    Un cache de 30 minutes est utilisé pour éviter les scrapes répétés.
    En cas d'échec de scraping, renvoie une liste vide et loggue un warning.
    """
    key = _normalize_gp_key(year, gp_name)
    now = datetime.now(timezone.utc)

    cached = _PENALTY_CACHE.get(key)
    if cached is not None:
        ts, data = cached
        if (now - ts) <= timedelta(seconds=SCRAPE_TTL_SECONDS):
            return data

    try:
        fia_penalties = _scrape_fia_documents(year, gp_name)
        f1_penalties = _scrape_f1_news_for_penalties(year, gp_name)
        all_penalties = fia_penalties + f1_penalties
    except Exception as exc:  # pragma: no cover - garde-fou
        logger.warning("Échec du scraping des pénalités: %s", exc)
        all_penalties = []

    _PENALTY_CACHE[key] = (now, all_penalties)
    return all_penalties


def _scrape_f1_news_for_dnf_risks(year: int, gp_name: str) -> Dict[str, float]:
    """
    Scrape les actualités F1 pour détecter les incidents mécaniques
    pendant les essais libres et construire un score de risque de DNF.
    """
    resp = _http_get(F1_NEWS_URL)
    if resp is None:
        return {}

    soup = BeautifulSoup(resp.text, "html.parser")
    articles = soup.find_all("a", href=True)

    gp_key = gp_name.lower()
    year_str = str(year)

    risk_scores: Dict[str, float] = {}

    incident_keywords = [
        "engine",
        "power unit",
        "gearbox",
        "hydraulic",
        "reliability",
        "smoke",
        "stopped on track",
        "lost power",
        "mechanical issue",
    ]
    session_keywords = ["practice", "fp1", "fp2", "fp3", "free practice"]

    for a in articles:
        title = (a.get_text() or "").strip()
        href = a["href"]
        text_lower = title.lower()

        if gp_key not in text_lower:
            continue

        if year_str not in text_lower and year_str not in href:
            pass

        if not any(sk in text_lower for sk in session_keywords):
            continue

        if not any(ik in text_lower for ik in incident_keywords):
            continue

        driver = _extract_driver_from_text(title)
        if not driver:
            continue

        # Chaque article incident augmente le risque de 0.2, max 1.0.
        prev = risk_scores.get(driver, 0.0)
        risk_scores[driver] = min(1.0, prev + 0.2)

    return risk_scores


def get_dnf_risks(year: int, gp_name: str) -> Dict[str, float]:
    """
    Retourne un score de risque mécanique de DNF par pilote (0-1).

    Basé sur les incidents mécaniques rapportés pendant les essais libres
    dans la section actualités du site officiel F1.
    """
    key = _normalize_gp_key(year, gp_name)
    now = datetime.now(timezone.utc)

    cached = _DNF_CACHE.get(key)
    if cached is not None:
        ts, data = cached
        if (now - ts) <= timedelta(seconds=SCRAPE_TTL_SECONDS):
            return data

    try:
        risks = _scrape_f1_news_for_dnf_risks(year, gp_name)
    except Exception as exc:  # pragma: no cover - garde-fou
        logger.warning("Échec du scraping des risques DNF: %s", exc)
        risks = {}

    _DNF_CACHE[key] = (now, risks)
    return risks


GRID_DECAY_ALPHA: float = 0.25


def _grid_weight(position: int) -> float:
    """
    Poids relatif d'un pilote en fonction de sa position de départ.

    On utilise un modèle exponentiel décroissant :
        weight(pos) = exp(-alpha * (pos - 1))
    """
    if position < 1:
        position = 1
    return float(pd.np.exp(-GRID_DECAY_ALPHA * (position - 1)))


def apply_grid_penalties(
    probabilities: pd.Series,
    penalties: List[Penalty],
) -> pd.Series:
    """
    Ajuste les probabilités de victoire en tenant compte des pénalités de grille.

    Approche :
    - on suppose que l'ordre des probabilités initiales reflète l'ordre
      de force/performance attendue (et donc approximativement la grille),
    - on calcule une position de départ implicite en ordonnant les pilotes
      du plus probable au moins probable,
    - pour chaque pénalité (k places), on décale la position implicite de k
      et on ajuste la probabilité proportionnellement au ratio
      weight(new_pos) / weight(old_pos),
    - on renormalise ensuite pour que la somme des probas reste à 1.

    Parameters
    ----------
    probabilities:
        Série pandas indexée par `driver_id` avec des probabilités (somme ~ 1).
    penalties:
        Liste de pénalités appliquées (voir dataclass `Penalty`).

    Returns
    -------
    pandas.Series
        Nouvelle série de probabilités renormalisées.
    """
    if probabilities.empty or not penalties:
        return probabilities

    # On travaille sur une copie pour ne pas muter l'entrée.
    probs = probabilities.copy().astype(float)
    if (probs < 0).any():
        probs = probs.clip(lower=0.0)

    # Ordre implicite de la grille (1 = plus forte probabilité).
    sorted_drivers = probs.sort_values(ascending=False).index.to_list()
    current_positions: Dict[str, int] = {
        driver: pos for pos, driver in enumerate(sorted_drivers, start=1)
    }

    # Application multiplicative des pénalités.
    for p in penalties:
        driver = p.driver_id
        if driver not in current_positions:
            # Il peut s'agir d'un format de nom différent; on ignore.
            continue

        old_pos = current_positions[driver]
        new_pos = old_pos + max(0, p.positions_lost)

        w_old = _grid_weight(old_pos)
        w_new = _grid_weight(new_pos)

        if w_old <= 0:
            continue

        factor = w_new / w_old
        # On pondère l'effet par la confiance dans la pénalité.
        factor = 1.0 + (factor - 1.0) * float(max(0.0, min(1.0, p.confidence)))

        probs.loc[driver] *= factor

    total = probs.sum()
    if total <= 0.0:
        # Fallback : distribution uniforme
        n = len(probs)
        return pd.Series([1.0 / n] * n, index=probs.index, name=probabilities.name)

    probs = probs / total
    probs.name = probabilities.name
    return probs


