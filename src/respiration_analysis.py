"""Разметка дыхательных состояний и описательная статистика по ним."""
from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)

STATE_ORDER = ("normal", "hold_inhale", "hold_exhale")


def classify_hold_candidates(
    candidates: Iterable[dict[str, float]],
    time_s: np.ndarray,
    base_ohm: np.ndarray,
) -> pd.DataFrame:
    """Дополняет кандидатов уровнем BASE_1 и предварительным типом задержки.

    Признак типа: уровень BASE_1 во время задержки относительно локального
    фона. После вдоха грудная клетка раздута, импеданс выше; после выдоха —
    ниже. Это лишь подсказка, окончательные границы задаются в конфигурации.
    """
    t = np.asarray(time_s)
    b = np.asarray(base_ohm)
    rows = []
    for cand in candidates:
        a, z = float(cand["start_s"]), float(cand["end_s"])
        m = (t >= a) & (t <= z)
        if not m.any():
            continue
        hold_level = float(np.median(b[m]))
        local_mask = ((t >= a - 120) & (t < a - 5)) | ((t > z + 5) & (t <= z + 120))
        local_level = float(np.median(b[local_mask])) if local_mask.any() else np.nan
        pre_mask = (t >= a - 45) & (t < a)
        pre_max = float(np.max(b[pre_mask])) if pre_mask.any() else np.nan
        delta = hold_level - local_level if np.isfinite(local_level) else np.nan
        if np.isfinite(delta) and delta > 0.30:
            suggested = "hold_inhale"
        elif np.isfinite(delta) and delta < -0.10:
            suggested = "hold_exhale"
        else:
            suggested = "uncertain"
        rows.append(
            {
                **cand,
                "base_hold_ohm": hold_level,
                "base_local_ohm": local_level,
                "base_delta_ohm": delta,
                "base_pre_max_ohm": pre_max,
                "suggested_type": suggested,
            }
        )
    return pd.DataFrame(rows)


def assign_states(
    cycles: pd.DataFrame,
    states: dict[str, list[list[float]]],
    guard_s: float = 2.0,
) -> pd.DataFrame:
    """Назначает каждому циклу состояние по времени R-зубца.

    Цикл включается, только если и начало, и конец R–R-интервала лежат
    внутри стабильной части интервала (с учётом guard_s).
    """
    df = cycles.copy()
    df["state"] = "other"
    df["state_interval_id"] = -1
    assigned = np.zeros(len(df), dtype=bool)
    interval_id = 0
    for state, intervals in states.items():
        for a, b in intervals:
            a2, b2 = float(a) + guard_s, float(b) - guard_s
            if b2 <= a2:
                continue
            mask = (
                (df["t_r_s"] >= a2)
                & (df["t_next_s"] <= b2)
                & (~assigned)
            )
            if mask.any():
                df.loc[mask, "state"] = state
                df.loc[mask, "state_interval_id"] = interval_id
                assigned |= mask.to_numpy()
            interval_id += 1
    return df


def state_intervals_table(states: dict[str, list[list[float]]], labels: dict[str, str]) -> pd.DataFrame:
    rows = []
    for state, intervals in states.items():
        for k, (a, b) in enumerate(intervals, start=1):
            rows.append(
                {
                    "state": state,
                    "state_label": labels.get(state, state),
                    "interval_id": k,
                    "start_s": float(a),
                    "end_s": float(b),
                    "duration_s": float(b - a),
                    "duration_min": float((b - a) / 60.0),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_ci(
    x: np.ndarray,
    statistic: str = "mean",
    n_boot: int = 2000,
    ci: float = 95.0,
    seed: int = 0,
) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    if statistic == "mean":
        vals = x[idx].mean(axis=1)
    elif statistic == "median":
        vals = np.median(x[idx], axis=1)
    else:
        raise ValueError(statistic)
    alpha = (100.0 - ci) / 2.0
    return (float(np.percentile(vals, alpha)), float(np.percentile(vals, 100 - alpha)))


def _describe(x: np.ndarray, prefix: str, seed: int = 0) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    out = {
        f"{prefix}_n": int(len(x)),
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_q1": float(np.percentile(x, 25)),
        f"{prefix}_q3": float(np.percentile(x, 75)),
        f"{prefix}_max": float(np.max(x)),
    }
    lo, hi = _bootstrap_ci(x, "mean", seed=seed)
    out[f"{prefix}_mean_ci95_low"] = lo
    out[f"{prefix}_mean_ci95_high"] = hi
    lo, hi = _bootstrap_ci(x, "median", seed=seed + 1)
    out[f"{prefix}_median_ci95_low"] = lo
    out[f"{prefix}_median_ci95_high"] = hi
    return out


def state_statistics(
    cycles: pd.DataFrame,
    states: dict[str, list[list[float]]],
    labels: dict[str, str],
    seed: int = 0,
) -> pd.DataFrame:
    """Описательная статистика ЧСС и УО по трём состояниям."""
    rows = []
    for state in STATE_ORDER:
        if state not in states:
            continue
        dur = sum(float(b) - float(a) for a, b in states[state])
        group = cycles[cycles["state"] == state]
        quality = group[group["quality"]]
        row: dict[str, Any] = {
            "state": state,
            "state_label": labels.get(state, state),
            "n_intervals": len(states[state]),
            "duration_s": dur,
            "n_cycles": int(len(group)),
            "n_quality": int(len(quality)),
            "fraction_quality": float(len(quality) / len(group)) if len(group) else np.nan,
        }
        row.update(_describe(quality["hr_bpm"].to_numpy(), "hr", seed))
        row.update(_describe(quality["sv1_ml"].to_numpy(), "sv1", seed))
        row.update(_describe(quality["sv2_ml"].to_numpy(), "sv2", seed))
        row.update(_describe(quality["sv1_norm_ml_cm2"].to_numpy(), "sv1_norm", seed))
        row.update(_describe(quality["te_s"].to_numpy(), "te", seed))
        row.update(_describe(quality["dzdt_max_ohm_s"].to_numpy(), "dzdt", seed))
        row.update(_describe(quality["z0_ohm"].to_numpy(), "z0", seed))
        rows.append(row)
    return pd.DataFrame(rows)


def block_means(
    cycles: pd.DataFrame,
    block_s: float = 10.0,
    min_cycles: int = 5,
) -> pd.DataFrame:
    """Средние по последовательным блокам (уменьшение псевдоповторностей)."""
    df = cycles[cycles["quality"]].copy()
    df["block_start_s"] = np.floor(df["t_r_s"] / block_s) * block_s
    rows = []
    for (state, block), group in df.groupby(["state", "block_start_s"], sort=True):
        if len(group) < min_cycles:
            continue
        rows.append(
            {
                "state": state,
                "block_start_s": float(block),
                "block_end_s": float(block + block_s),
                "n_cycles": int(len(group)),
                "hr_mean_bpm": float(group["hr_bpm"].mean()),
                "sv1_mean_ml": float(group["sv1_ml"].mean()),
                "sv2_mean_ml": float(group["sv2_ml"].mean()),
                "te_mean_s": float(group["te_s"].mean()),
                "z0_mean_ohm": float(group["z0_ohm"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out["block_id"] = out.groupby("state").cumcount()
    return out


def interval_statistics(
    cycles: pd.DataFrame,
    states: dict[str, list[list[float]]],
    labels: dict[str, str],
    guard_s: float = 2.0,
) -> pd.DataFrame:
    """Показатели для каждого отдельного интервала состояния.

    В отличие от сводной таблицы по состояниям, здесь сохранены границы,
    длительность и число циклов каждого интервала.
    """
    rows = []
    for state in STATE_ORDER:
        for k, (a, b) in enumerate(states.get(state, []), start=1):
            a2, b2 = float(a) + guard_s, float(b) - guard_s
            m = (
                (cycles["t_r_s"] >= a2)
                & (cycles["t_next_s"] <= b2)
            )
            group = cycles[m]
            quality = group[group["quality"]] if "quality" in group.columns else group
            row = {
                "state": state,
                "state_label": labels.get(state, state),
                "interval_id": k,
                "start_s": float(a),
                "end_s": float(b),
                "duration_s": float(b - a),
                "n_cycles": int(len(group)),
                "n_quality": int(len(quality)),
                "hr_mean_bpm": float(quality["hr_bpm"].mean()) if len(quality) else np.nan,
                "hr_sd_bpm": float(quality["hr_bpm"].std(ddof=1)) if len(quality) > 1 else np.nan,
                "sv1_mean_ml": float(quality["sv1_ml"].mean()) if len(quality) else np.nan,
                "sv1_sd_ml": float(quality["sv1_ml"].std(ddof=1)) if len(quality) > 1 else np.nan,
                "sv2_mean_ml": float(quality["sv2_ml"].mean()) if len(quality) else np.nan,
                "te_mean_s": float(quality["te_s"].mean()) if len(quality) else np.nan,
                "z0_mean_ohm": float(quality["z0_ohm"].mean()) if len(quality) else np.nan,
            }
            rows.append(row)
    return pd.DataFrame(rows)


def maneuver_table(
    cycles: pd.DataFrame,
    states: dict[str, list[list[float]]],
    labels: dict[str, str],
    local_window_s: float = 60.0,
    local_guard_s: float = 12.0,
) -> pd.DataFrame:
    """Сравнение каждой задержки с локальным фоном до/после неё."""
    rows = []
    quality = cycles[cycles["quality"]]
    for state in ("hold_inhale", "hold_exhale"):
        for k, (a, b) in enumerate(states.get(state, []), start=1):
            hold = quality[(quality["t_r_s"] >= a) & (quality["t_next_s"] <= b)]
            pre = quality[
                (quality["t_r_s"] >= a - local_window_s)
                & (quality["t_next_s"] <= a - local_guard_s)
            ]
            post = quality[
                (quality["t_r_s"] >= b + local_guard_s)
                & (quality["t_next_s"] <= b + local_window_s)
            ]
            local = pd.concat([pre, post])
            if len(hold) == 0:
                continue
            row: dict[str, Any] = {
                "state": state,
                "state_label": labels.get(state, state),
                "interval_id": k,
                "start_s": float(a),
                "end_s": float(b),
                "duration_s": float(b - a),
                "n_hold": int(len(hold)),
                "n_local": int(len(local)),
                "hr_hold_mean": float(hold["hr_bpm"].mean()),
                "sv1_hold_mean": float(hold["sv1_ml"].mean()),
                "sv2_hold_mean": float(hold["sv2_ml"].mean()),
                "te_hold_mean": float(hold["te_s"].mean()),
            }
            if len(local):
                row.update(
                    {
                        "hr_local_mean": float(local["hr_bpm"].mean()),
                        "sv1_local_mean": float(local["sv1_ml"].mean()),
                        "sv2_local_mean": float(local["sv2_ml"].mean()),
                        "te_local_mean": float(local["te_s"].mean()),
                        "delta_hr_bpm": row["hr_hold_mean"] - float(local["hr_bpm"].mean()),
                        "delta_sv1_ml": row["sv1_hold_mean"] - float(local["sv1_ml"].mean()),
                        "delta_sv2_ml": row["sv2_hold_mean"] - float(local["sv2_ml"].mean()),
                        "delta_te_s": row["te_hold_mean"] - float(local["te_s"].mean()),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def save_respiration_outputs(
    candidates: pd.DataFrame,
    intervals: pd.DataFrame,
    state_stats: pd.DataFrame,
    blocks: pd.DataFrame,
    maneuvers: pd.DataFrame,
    out_dir: str,
) -> None:
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out / "breath_hold_candidates.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(out / "respiration_intervals.csv", index=False, encoding="utf-8-sig")
    state_stats.to_csv(out / "state_statistics.csv", index=False, encoding="utf-8-sig")
    blocks.to_csv(out / "state_block_means.csv", index=False, encoding="utf-8-sig")
    maneuvers.to_csv(out / "maneuver_comparison.csv", index=False, encoding="utf-8-sig")
    LOGGER.info("Таблицы дыхательных состояний сохранены в %s", out)
