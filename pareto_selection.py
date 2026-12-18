from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SELECTION_TOLERANCE = 1e-12
# Historical public name retained for imports outside this repository.
KNEE_TOLERANCE = SELECTION_TOLERANCE
NORM_TOLERANCE = 1e-9
STABILITY_COL = "stability"
DBCV_COL = "dbcv_umap"
SELECTED_CONFIGURATION_LEGEND = "Selected configuration"


def identify_pareto_front(
    df_role: pd.DataFrame,
    *,
    stability_col: str = STABILITY_COL,
    dbcv_col: str = DBCV_COL,
) -> pd.DataFrame:
    """Mark Pareto-optimal configurations (both objectives maximized).

    Configuration ``c'`` dominates ``c`` when
    ``DBCV(c') >= DBCV(c)`` and ``S_R(c') >= S_R(c)`` with at least one strict
    inequality. The Pareto set contains all non-dominated configurations.
    """
    result = df_role.copy()
    result["is_pareto"] = False
    result["on_pareto"] = False
    result["selected"] = False
    result["is_selected_tchebycheff"] = False
    if (
        result.empty
        or stability_col not in result.columns
        or dbcv_col not in result.columns
    ):
        return result
    usable = result[stability_col].notna() & result[dbcv_col].notna()
    if not usable.any():
        return result
    pool = result.loc[usable]
    indices = pool.index.to_list()
    stabilities = pool[stability_col].astype(float).to_numpy()
    dbcvs = pool[dbcv_col].astype(float).to_numpy()
    on_pareto = np.ones(len(indices), dtype=bool)
    for i in range(len(indices)):
        dominated = (
            (stabilities >= stabilities[i])
            & (dbcvs >= dbcvs[i])
            & ((stabilities > stabilities[i]) | (dbcvs > dbcvs[i]))
        )
        other_dominates = np.any(dominated & (np.arange(len(indices)) != i))
        if other_dominates:
            on_pareto[i] = False
    pareto_index = np.asarray(indices)[on_pareto]
    result.loc[pareto_index, "is_pareto"] = True
    result.loc[pareto_index, "on_pareto"] = True
    return result


def normalize_pareto_objectives(
    df_pareto: pd.DataFrame,
    *,
    stability_col: str = STABILITY_COL,
    dbcv_col: str = DBCV_COL,
    role: str | None = None,
) -> pd.DataFrame:
    """Min–max normalize ``S_R`` and ``DBCV`` within the role Pareto set."""
    result = df_pareto.copy()
    result["stability_normalized"] = np.nan
    result["dbcv_normalized"] = np.nan
    if result.empty:
        return result
    stabilities = result[stability_col].astype(float)
    dbcvs = result[dbcv_col].astype(float)
    s_min, s_max = float(stabilities.min()), float(stabilities.max())
    d_min, d_max = float(dbcvs.min()), float(dbcvs.max())
    role_label = role or str(result.get("role", pd.Series(["?"])).iloc[0])
    if np.isclose(d_max, d_min, rtol=0.0, atol=SELECTION_TOLERANCE):
        warnings.warn(
            f"[{role_label}] DBCV is constant on the Pareto front; "
            "all Pareto configurations receive normalized DBCV = 1.",
            stacklevel=2,
        )
        result["dbcv_normalized"] = 1.0
    else:
        result["dbcv_normalized"] = (dbcvs - d_min) / (d_max - d_min)
    if np.isclose(s_max, s_min, rtol=0.0, atol=SELECTION_TOLERANCE):
        warnings.warn(
            f"[{role_label}] S_R is constant on the Pareto front; "
            "all Pareto configurations receive normalized S_R = 1.",
            stacklevel=2,
        )
        result["stability_normalized"] = 1.0
    else:
        result["stability_normalized"] = (stabilities - s_min) / (s_max - s_min)
    return result


def compute_tchebycheff_scores(
    df_pareto: pd.DataFrame,
    *,
    dbcv_norm_col: str = "dbcv_normalized",
    stability_norm_col: str = "stability_normalized",
) -> pd.DataFrame:
    """Compute primary and secondary shortfalls from the ideal point ``(1, 1)``."""
    result = df_pareto.copy()
    d_norm = result[dbcv_norm_col].astype(float)
    s_norm = result[stability_norm_col].astype(float)
    delta_d = 1.0 - d_norm
    delta_s = 1.0 - s_norm
    result["dbcv_normalized_shortfall"] = delta_d
    result["stability_normalized_shortfall"] = delta_s
    result["tchebycheff_max_shortfall"] = np.maximum(delta_d, delta_s)
    result["total_normalized_shortfall"] = delta_d + delta_s
    return result


def _configuration_order_key(configuration_id: object) -> tuple[int, str]:
    """Return the encoded configuration order, with a lexical fallback."""
    text = str(configuration_id)
    suffix = text.rsplit("_cfg_", 1)
    if len(suffix) == 2 and suffix[1].isdigit():
        return int(suffix[1]), text
    return np.iinfo(np.int64).max, text


def _select_tchebycheff_from_pareto(
    pareto: pd.DataFrame,
    *,
    stability_col: str = STABILITY_COL,
    dbcv_col: str = DBCV_COL,
    configuration_col: str = "configuration_id",
) -> tuple[str, pd.DataFrame, str]:
    """Select by ``min T_inf``, ``min T_1``, ``max S_R``, then config order."""
    normalized = normalize_pareto_objectives(
        pareto,
        stability_col=stability_col,
        dbcv_col=dbcv_col,
        role=(
            str(pareto["role"].iloc[0])
            if "role" in pareto.columns and not pareto.empty
            else None
        ),
    )
    scored = compute_tchebycheff_scores(normalized)
    min_t_inf = float(scored["tchebycheff_max_shortfall"].min())
    primary = scored.loc[
        np.isclose(
            scored["tchebycheff_max_shortfall"].astype(float),
            min_t_inf,
            rtol=0.0,
            atol=SELECTION_TOLERANCE,
        )
    ]
    scored["is_tchebycheff_minimizer"] = scored.index.isin(primary.index)
    scored["is_stability_tie_break_candidate"] = False
    if len(primary) == 1:
        selected = primary.iloc[0]
        tie_break = "not_required"
        secondary = primary
    else:
        min_t_one = float(primary["total_normalized_shortfall"].min())
        secondary = primary.loc[
            np.isclose(
                primary["total_normalized_shortfall"].astype(float),
                min_t_one,
                rtol=0.0,
                atol=SELECTION_TOLERANCE,
            )
        ]
        if len(secondary) == 1:
            selected = secondary.iloc[0]
            tie_break = "total_normalized_shortfall"
        else:
            scored["is_stability_tie_break_candidate"] = scored.index.isin(
                secondary.index
            )
            max_stability = float(secondary[stability_col].max())
            stability_candidates = secondary.loc[
                np.isclose(
                    secondary[stability_col].astype(float),
                    max_stability,
                    rtol=0.0,
                    atol=SELECTION_TOLERANCE,
                )
            ]
            if len(stability_candidates) == 1:
                selected = stability_candidates.iloc[0]
                tie_break = "max_stability"
            else:
                selected = sorted(
                    (row for _, row in stability_candidates.iterrows()),
                    key=lambda row: _configuration_order_key(row[configuration_col]),
                )[0]
                tie_break = "configuration_order_after_stability"
    scored["is_total_shortfall_minimizer"] = scored.index.isin(secondary.index)
    return str(selected[configuration_col]), scored, tie_break


def select_tchebycheff_configuration(
    df_role: pd.DataFrame,
    *,
    stability_col: str = STABILITY_COL,
    dbcv_col: str = DBCV_COL,
) -> tuple[pd.DataFrame, str, str]:
    """Apply Pareto screening and normalized Tchebycheff reference selection."""
    marked = identify_pareto_front(
        df_role, stability_col=stability_col, dbcv_col=dbcv_col
    )
    score_columns = (
        "stability_normalized",
        "dbcv_normalized",
        "stability_normalized_shortfall",
        "dbcv_normalized_shortfall",
        "tchebycheff_max_shortfall",
        "total_normalized_shortfall",
    )
    for column in score_columns:
        marked[column] = np.nan
    marked["is_tchebycheff_minimizer"] = False
    marked["is_total_shortfall_minimizer"] = False
    marked["is_stability_tie_break_candidate"] = False
    marked["selection_tie_break"] = ""
    pareto = marked.loc[marked["is_pareto"]].copy()
    if pareto.empty:
        return marked, "", "none"
    if len(pareto) == 1:
        selected_id = str(pareto.iloc[0]["configuration_id"])
        selected_mask = marked["configuration_id"].astype(str).eq(selected_id)
        marked.loc[selected_mask, "is_selected_tchebycheff"] = True
        marked.loc[selected_mask, "selected"] = True
        marked.loc[selected_mask, "selection_tie_break"] = "not_required"
        return marked, selected_id, "single_pareto"

    selected_id, scored, tie_break = _select_tchebycheff_from_pareto(
        pareto,
        stability_col=stability_col,
        dbcv_col=dbcv_col,
    )
    lookup_columns = [
        *score_columns,
        "is_tchebycheff_minimizer",
        "is_total_shortfall_minimizer",
        "is_stability_tie_break_candidate",
    ]
    score_lookup = scored.set_index("configuration_id")[lookup_columns].to_dict("index")
    for column in lookup_columns:
        marked[column] = (
            marked["configuration_id"]
            .astype(str)
            .map(
                lambda configuration_id, col=column: score_lookup.get(
                    configuration_id, {}
                ).get(col, False if col.startswith("is_") else np.nan)
            )
        )
    selected_mask = marked["configuration_id"].astype(str).eq(selected_id)
    marked.loc[selected_mask, "is_selected_tchebycheff"] = True
    marked.loc[selected_mask, "selected"] = True
    marked.loc[selected_mask, "selection_tie_break"] = tie_break
    return marked, selected_id, "normalized_tchebycheff"
