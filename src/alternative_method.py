"""Альтернативный (амплитудный) расчёт УО и сравнение методов.

Метод 2 использует не максимальную производную, а размах систолической
волны ΔZ. Это эквивалентно треугольной аппроксимации волны dZ/dt:
    dZ/dt_max ≈ ΔZ_syst / te,   SV ≈ rho L^2 / Z0^2 * ΔZ_syst.
Метод не является клинически валидированным и служит для проверки
чувствительности результата к способу оценки.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def comparison_statistics(cycles: pd.DataFrame) -> dict[str, Any]:
    """Сравнение SV1 (Кубичек) и SV2 (амплитудный) на одних и тех же циклах."""
    clean = cycles[cycles["quality"]].copy()
    if len(clean) < 2:
        return {"n": int(len(clean)), "note": "Недостаточно качественных циклов"}
    sv1 = clean["sv1_ml"].to_numpy(dtype=float)
    sv2 = clean["sv2_ml"].to_numpy(dtype=float)
    diff = sv1 - sv2
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_low = mean_diff - 1.96 * sd_diff
    loa_high = mean_diff + 1.96 * sd_diff
    ratio = sv1 / sv2
    ratio = ratio[np.isfinite(ratio) & (sv2 != 0)]
    return {
        "n": int(len(clean)),
        "sv1_mean": float(np.mean(sv1)),
        "sv1_sd": float(np.std(sv1, ddof=1)),
        "sv1_median": float(np.median(sv1)),
        "sv1_min": float(np.min(sv1)),
        "sv1_max": float(np.max(sv1)),
        "sv2_mean": float(np.mean(sv2)),
        "sv2_sd": float(np.std(sv2, ddof=1)),
        "sv2_median": float(np.median(sv2)),
        "sv2_min": float(np.min(sv2)),
        "sv2_max": float(np.max(sv2)),
        "mean_diff_ml": mean_diff,
        "sd_diff_ml": sd_diff,
        "loa_low_ml": float(loa_low),
        "loa_high_ml": float(loa_high),
        "pearson_r": float(np.corrcoef(sv1, sv2)[0, 1]),
        "spearman_rho": float(pd.Series(sv1).corr(pd.Series(sv2), method="spearman")),
        "mean_ratio_sv1_sv2": float(np.mean(ratio)) if len(ratio) else np.nan,
        "median_ratio_sv1_sv2": float(np.median(ratio)) if len(ratio) else np.nan,
    }


def comparison_table(cycles: pd.DataFrame) -> pd.DataFrame:
    """Таблица «метрика — метод 1 — метод 2» для отчёта."""
    stats = comparison_statistics(cycles)
    if "note" in stats:
        return pd.DataFrame([stats])
    rows = [
        ("n", stats["n"], stats["n"]),
        ("Среднее, мл", stats["sv1_mean"], stats["sv2_mean"]),
        ("СКО, мл", stats["sv1_sd"], stats["sv2_sd"]),
        ("Медиана, мл", stats["sv1_median"], stats["sv2_median"]),
        ("Минимум, мл", stats["sv1_min"], stats["sv2_min"]),
        ("Максимум, мл", stats["sv1_max"], stats["sv2_max"]),
    ]
    df = pd.DataFrame(rows, columns=["metric", "sv1_kubicek", "sv2_amplitude"])
    extra = pd.DataFrame(
        [
            ("Средняя разница SV1−SV2, мл", stats["mean_diff_ml"], np.nan),
            ("СКО разницы, мл", stats["sd_diff_ml"], np.nan),
            ("Нижняя граница согласия, мл", stats["loa_low_ml"], np.nan),
            ("Верхняя граница согласия, мл", stats["loa_high_ml"], np.nan),
            ("Корреляция Пирсона", stats["pearson_r"], np.nan),
            ("Корреляция Спирмена", stats["spearman_rho"], np.nan),
            ("Среднее отношение SV1/SV2", stats["mean_ratio_sv1_sv2"], np.nan),
            ("Медиана отношения SV1/SV2", stats["median_ratio_sv1_sv2"], np.nan),
        ],
        columns=["metric", "sv1_kubicek", "sv2_amplitude"],
    )
    return pd.concat([df, extra], ignore_index=True)


def state_method_comparison(cycles: pd.DataFrame) -> pd.DataFrame:
    """Средние SV1/SV2 по дыхательным состояниям."""
    if "state" not in cycles.columns:
        return pd.DataFrame()
    clean = cycles[cycles["quality"]]
    rows = []
    for state, group in clean.groupby("state", sort=False):
        if len(group) == 0:
            continue
        rows.append(
            {
                "state": state,
                "n": int(len(group)),
                "sv1_mean_ml": float(group["sv1_ml"].mean()),
                "sv1_sd_ml": float(group["sv1_ml"].std(ddof=1)),
                "sv2_mean_ml": float(group["sv2_ml"].mean()),
                "sv2_sd_ml": float(group["sv2_ml"].std(ddof=1)),
                "mean_diff_ml": float((group["sv1_ml"] - group["sv2_ml"]).mean()),
                "ratio_mean": float((group["sv1_ml"] / group["sv2_ml"]).mean()),
            }
        )
    return pd.DataFrame(rows)
