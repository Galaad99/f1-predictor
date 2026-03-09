from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

# Poids du modèle de scoring (niveau 1)
WEIGHTS: Dict[str, float] = {
    "w1": 0.30,  # importance de la position en qualifications
    "w2": 0.25,  # importance de l'écart à la pole
    "w3": 0.20,  # importance de l'historique de podium sur le circuit
    "w4": 0.15,  # importance de la forme récente
    "w5": 0.10,  # importance du taux de DNF (fiabilité)
}

# Paramètres globaux
SOFTMAX_EPS: float = 0.01  # borne min/max pour les probabilités
PODIUM_MONTE_CARLO_RUNS: int = 10_000


def _normalize_quali_gap(gaps: pd.Series) -> pd.Series:
    """
    Normalise l'écart à la pole dans [0, 1].

    0  -> pole (aucun écart)
    1  -> plus grand écart du plateau
    NaN -> 1 (pénalisation maximale, donc (1 - gap_norm) = 0)
    """
    gaps = gaps.astype(float).replace([np.inf, -np.inf], np.nan)
    max_gap = gaps.max(skipna=True)
    if not np.isfinite(max_gap) or max_gap <= 0:
        return pd.Series(1.0, index=gaps.index)

    norm = (gaps / max_gap).clip(0.0, 1.0)
    return norm.fillna(1.0)


def _squash_distribution(probs: np.ndarray, eps: float = SOFTMAX_EPS) -> np.ndarray:
    """
    Contraint une distribution de probas dans [eps, 1-eps] tout en conservant
    la somme à 1.

    La transformation utilisée est :
        p' = eps + (1 - 2*eps) * p
    suivie d'une renormalisation pour corriger les erreurs numériques.
    """
    probs = np.asarray(probs, dtype=float)
    n = probs.size
    if n == 0:
        return probs

    factor = 1.0 - 2.0 * eps
    if factor <= 0.0:
        # Cas pathologique : on retourne une distribution uniforme.
        return np.ones_like(probs) / n

    scaled = eps + factor * probs
    total = scaled.sum()
    if total <= 0.0 or not np.isfinite(total):
        return np.ones_like(probs) / n

    return scaled / total


def _compute_raw_scores(race_features: pd.DataFrame) -> pd.Series:
    """
    Calcule les scores bruts (niveau 1) pour chaque pilote.

    Les colonnes attendues dans `race_features` sont :
    - quali_position
    - quali_gap_to_pole
    - circuit_podium_rate
    - recent_form_score
    - dnf_rate
    """
    if "driver_id" not in race_features.columns:
        raise ValueError("race_features doit contenir une colonne 'driver_id'.")

    df = race_features.set_index("driver_id", drop=False)

    quali_position = df["quali_position"].astype(float)
    quali_gap = df["quali_gap_to_pole"].astype(float)
    circuit_podium_rate = df["circuit_podium_rate"].astype(float)
    recent_form_score = df["recent_form_score"].astype(float)
    dnf_rate = df["dnf_rate"].astype(float)

    # 1 / position de quali
    inv_quali_pos = 1.0 / quali_position.replace(0.0, np.nan)
    inv_quali_pos = inv_quali_pos.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Écart normalisé à la pole
    gap_norm = _normalize_quali_gap(quali_gap)

    # Remplacement des NaN par 0 pour les features de type score
    circuit_podium_rate = circuit_podium_rate.fillna(0.0).clip(0.0, 1.0)
    recent_form_score = recent_form_score.fillna(0.0).clip(0.0, 1.0)
    dnf_rate = dnf_rate.fillna(0.5).clip(0.0, 1.0)  # a priori neutre

    w1 = WEIGHTS["w1"]
    w2 = WEIGHTS["w2"]
    w3 = WEIGHTS["w3"]
    w4 = WEIGHTS["w4"]
    w5 = WEIGHTS["w5"]

    raw_score = (
        w1 * inv_quali_pos
        + w2 * (1.0 - gap_norm)
        + w3 * circuit_podium_rate
        + w4 * recent_form_score
        + w5 * (1.0 - dnf_rate)
    )

    # Si tous les scores sont nuls ou NaN, on évite une distribution dégénérée.
    if (raw_score.fillna(0.0) == 0.0).all():
        raw_score = pd.Series(
            np.ones(len(raw_score)), index=raw_score.index, name="raw_score"
        )
    else:
        raw_score = raw_score.fillna(0.0)

    raw_score.name = "raw_score"
    return raw_score


def compute_confidence_scores(race_features: pd.DataFrame) -> pd.Series:
    """
    Calcule un score de confiance par pilote basé sur `data_completeness`.

    Parameters
    ----------
    race_features:
        DataFrame tel que retourné par `build_race_features`, contenant
        au minimum les colonnes `driver_id` et `data_completeness`.

    Returns
    -------
    pandas.Series
        Série indexée par `driver_id`, avec des valeurs dans [0, 1].

    Exemple
    -------
    >>> import pandas as pd
    >>> from f1_predictor.model.probability import compute_confidence_scores
    >>> rf = pd.DataFrame({
    ...     "driver_id": ["VER", "LEC"],
    ...     "data_completeness": [0.9, 0.6],
    ... })
    >>> cs = compute_confidence_scores(rf)
    >>> float(cs.loc["VER"])
    0.9
    """
    if "driver_id" not in race_features.columns:
        raise ValueError("race_features doit contenir une colonne 'driver_id'.")
    if "data_completeness" not in race_features.columns:
        raise ValueError("race_features doit contenir une colonne 'data_completeness'.")

    df = race_features.set_index("driver_id", drop=False)
    scores = df["data_completeness"].astype(float)
    scores = scores.clip(0.0, 1.0).fillna(0.0)
    scores.name = "confidence_score"
    return scores


def compute_win_probabilities(race_features: pd.DataFrame) -> pd.Series:
    """
    Calcule les probabilités de victoire par pilote (niveau 2).

    La somme des probabilités est égale à 1, et chaque probabilité est
    contrainte dans [0.01, 0.99].

    Parameters
    ----------
    race_features:
        DataFrame tel que retourné par `build_race_features`.

    Returns
    -------
    pandas.Series
        Série indexée par `driver_id` contenant les probabilités de victoire.

    Exemple
    -------
    >>> import pandas as pd
    >>> from f1_predictor.model.probability import compute_win_probabilities
    >>> rf = pd.DataFrame({
    ...     "driver_id": ["VER", "LEC"],
    ...     "quali_position": [1.0, 2.0],
    ...     "quali_gap_to_pole": [0.0, 0.2],
    ...     "circuit_podium_rate": [0.8, 0.4],
    ...     "recent_form_score": [0.9, 0.6],
    ...     "dnf_rate": [0.1, 0.2],
    ... })
    >>> win_probs = compute_win_probabilities(rf)
    >>> round(float(win_probs.sum()), 6)
    1.0
    """
    raw_score = _compute_raw_scores(race_features)

    scores = raw_score.to_numpy(dtype=float)
    # Softmax numériquement stable
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    if not np.isfinite(exp_scores).any() or exp_scores.sum() <= 0.0:
        probs = np.ones_like(exp_scores) / len(exp_scores)
    else:
        probs = exp_scores / exp_scores.sum()

    probs = _squash_distribution(probs, eps=SOFTMAX_EPS)

    win_probs = pd.Series(probs, index=raw_score.index, name="win_probability")
    return win_probs


def compute_podium_probabilities(race_features: pd.DataFrame) -> pd.Series:
    """
    Estime les probabilités de podium par pilote via Monte Carlo.

    Pour chaque simulation, on tire un top 3 sans remise en utilisant
    les probabilités de victoire comme distribution de probabilité.

    Parameters
    ----------
    race_features:
        DataFrame tel que retourné par `build_race_features`.

    Returns
    -------
    pandas.Series
        Série indexée par `driver_id` avec le taux de podium simulé (0.01-0.99).
    """
    win_probs = compute_win_probabilities(race_features)
    drivers = win_probs.index.to_list()
    n_drivers = len(drivers)

    if n_drivers == 0:
        return pd.Series(dtype=float)

    p = win_probs.to_numpy(dtype=float)
    p = p / p.sum()  # sécurité

    podium_counts = np.zeros(n_drivers, dtype=int)
    rng = np.random.default_rng()

    k = min(3, n_drivers)
    for _ in range(PODIUM_MONTE_CARLO_RUNS):
        chosen_indices = rng.choice(n_drivers, size=k, replace=False, p=p)
        podium_counts[chosen_indices] += 1

    podium_probs = podium_counts.astype(float) / float(PODIUM_MONTE_CARLO_RUNS)
    podium_probs = np.clip(podium_probs, SOFTMAX_EPS, 1.0 - SOFTMAX_EPS)

    return pd.Series(podium_probs, index=drivers, name="podium_probability")


def _compute_pole_raw_scores(race_features: pd.DataFrame) -> pd.Series:
    """
    Calcule des scores bruts pour la pole position, basés uniquement sur
    les informations de qualifications.
    """
    if "driver_id" not in race_features.columns:
        raise ValueError("race_features doit contenir une colonne 'driver_id'.")

    df = race_features.set_index("driver_id", drop=False)

    quali_position = df["quali_position"].astype(float)
    quali_gap = df["quali_gap_to_pole"].astype(float)

    inv_quali_pos = 1.0 / quali_position.replace(0.0, np.nan)
    inv_quali_pos = inv_quali_pos.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gap_norm = _normalize_quali_gap(quali_gap)

    w1 = WEIGHTS["w1"]
    w2 = WEIGHTS["w2"]

    raw_score = w1 * inv_quali_pos + w2 * (1.0 - gap_norm)
    if (raw_score.fillna(0.0) == 0.0).all():
        raw_score = pd.Series(
            np.ones(len(raw_score)), index=raw_score.index, name="raw_pole_score"
        )
    else:
        raw_score = raw_score.fillna(0.0)

    raw_score.name = "raw_pole_score"
    return raw_score


def compute_pole_probabilities(race_features: pd.DataFrame) -> pd.Series:
    """
    Calcule les probabilités de pole position par pilote.

    Ce calcul est basé exclusivement sur :
    - la position en qualifications (`quali_position`)
    - l'écart à la pole (`quali_gap_to_pole`)

    Parameters
    ----------
    race_features:
        DataFrame tel que retourné par `build_race_features`.

    Returns
    -------
    pandas.Series
        Série indexée par `driver_id` contenant les probabilités de pole.
    """
    raw_score = _compute_pole_raw_scores(race_features)

    scores = raw_score.to_numpy(dtype=float)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    if not np.isfinite(exp_scores).any() or exp_scores.sum() <= 0.0:
        probs = np.ones_like(exp_scores) / len(exp_scores)
    else:
        probs = exp_scores / exp_scores.sum()

    probs = _squash_distribution(probs, eps=SOFTMAX_EPS)
    pole_probs = pd.Series(probs, index=raw_score.index, name="pole_probability")
    return pole_probs


if __name__ == "__main__":
    # Tests unitaires basiques avec un petit jeu de données synthétiques.

    data = {
        "driver_id": ["A", "B", "C"],
        "team_id": ["T1", "T1", "T2"],
        "quali_position": [1.0, 2.0, 3.0],
        "quali_gap_to_pole": [0.0, 0.2, 0.5],
        "avg_race_pace_delta": [0.0, 0.1, 0.3],
        "circuit_win_rate": [0.5, 0.1, 0.0],
        "circuit_podium_rate": [0.8, 0.3, 0.1],
        "recent_form_score": [0.9, 0.5, 0.2],
        "dnf_rate": [0.1, 0.2, 0.3],
        "team_quali_delta": [0.1, -0.1, 0.0],
        "data_completeness": [1.0, 1.0, 1.0],
    }
    rf = pd.DataFrame(data)

    # Probabilités de victoire
    win_probs = compute_win_probabilities(rf)
    assert abs(float(win_probs.sum()) - 1.0) < 1e-6
    assert ((win_probs >= SOFTMAX_EPS) & (win_probs <= 1.0 - SOFTMAX_EPS)).all()

    # Probabilités de podium
    podium_probs = compute_podium_probabilities(rf)
    assert ((podium_probs >= SOFTMAX_EPS) & (podium_probs <= 1.0 - SOFTMAX_EPS)).all()

    # Probabilités de pole
    pole_probs = compute_pole_probabilities(rf)
    assert abs(float(pole_probs.sum()) - 1.0) < 1e-6
    assert ((pole_probs >= SOFTMAX_EPS) & (pole_probs <= 1.0 - SOFTMAX_EPS)).all()

    # Scores de confiance
    conf_scores = compute_confidence_scores(rf)
    assert ((conf_scores >= 0.0) & (conf_scores <= 1.0)).all()

    print("Tests basiques OK.")

