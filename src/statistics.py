"""Статистический анализ дыхательных состояний.

Основная единица анализа — 10-секундный блок, а не отдельный кардиоцикл:
циклы внутри одной записи зависимы, поэтому псевдоповторность нужно
уменьшать. Дополнительно приводятся тесты на уровне циклов (как
чувствительность) и парные сравнения задержек с локальным фоном.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)


def holm_correction(pvalues: Iterable[float]) -> np.ndarray:
    """Поправка Холма–Бонферрони."""
    p = np.asarray(list(pvalues), dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Размер эффекта Клиффа: P(X>Y)-P(X<Y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    # Векторизованно через сортировку, чтобы не строить матрицу n×m
    ys = np.sort(y)
    less = np.searchsorted(ys, x, side="left")
    greater = len(ys) - np.searchsorted(ys, x, side="right")
    return float((less.sum() - greater.sum()) / (len(x) * len(y)))


def normality_test(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "test": "—", "statistic": np.nan, "p_value": np.nan}
    if n <= 5000:
        stat, p = stats.shapiro(x)
        test = "Shapiro-Wilk"
    else:
        stat, p = stats.normaltest(x)
        test = "D'Agostino K²"
    return {"n": n, "test": test, "statistic": float(stat), "p_value": float(p)}


def _eta_squared(groups: list[np.ndarray]) -> float:
    all_x = np.concatenate(groups)
    grand = np.mean(all_x)
    ss_between = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups)
    ss_total = np.sum((all_x - grand) ** 2)
    return float(ss_between / ss_total) if ss_total > 0 else np.nan


def _epsilon_squared(h: float, n: int, k: int) -> float:
    if n <= k:
        return np.nan
    return float(max(0.0, (h - k + 1) / (n - k)))


def _anova_with_tukey(groups: list[np.ndarray], labels: list[str]) -> tuple[float, float, pd.DataFrame | None]:
    stat, p = stats.f_oneway(*groups)
    tukey_df = None
    try:
        tukey = stats.tukey_hsd(*groups)
        rows = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                rows.append(
                    {
                        "group_a": labels[i],
                        "group_b": labels[j],
                        "statistic": float(tukey.statistic[i, j]),
                        "p_value": float(tukey.pvalue[i, j]),
                    }
                )
        tukey_df = pd.DataFrame(rows)
    except Exception as exc:  # статистическая функция может отсутствовать
        LOGGER.warning("Tukey HSD недоступен: %s", exc)
    return float(stat), float(p), tukey_df


def _pairwise_mannwhitney(
    groups: dict[str, np.ndarray],
    labels: dict[str, str],
) -> pd.DataFrame:
    names = list(groups.keys())
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = groups[names[i]], groups[names[j]]
            if len(a) < 3 or len(b) < 3:
                continue
            stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append(
                {
                    "group_a": names[i],
                    "group_b": names[j],
                    "label_a": labels.get(names[i], names[i]),
                    "label_b": labels.get(names[j], names[j]),
                    "n_a": int(len(a)),
                    "n_b": int(len(b)),
                    "statistic": float(stat),
                    "p_value": float(p),
                    "cliffs_delta": cliffs_delta(a, b),
                }
            )
    if rows:
        df = pd.DataFrame(rows)
        df["p_holm"] = holm_correction(df["p_value"].to_numpy())
        df["correction"] = "Holm"
        return df
    return pd.DataFrame()


def compare_states(
    blocks: pd.DataFrame,
    labels: dict[str, str],
    endpoints: dict[str, str] | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Сравнивает состояния на уровне блоков.

    Возвращает:
    - таблицу основных тестов (одна строка на endpoint);
    - таблицу парных сравнений;
    - словарь с нормальностью и предпосылками.
    """
    if endpoints is None:
        endpoints = {
            "hr_mean_bpm": "ЧСС, уд/мин",
            "sv1_mean_ml": "УО Кубичек, мл",
            "sv2_mean_ml": "УО амплитудный, мл",
        }
    main_rows: list[dict[str, Any]] = []
    pair_frames: list[pd.DataFrame] = []
    diagnostics: dict[str, Any] = {}

    for col, human in endpoints.items():
        if col not in blocks.columns:
            continue
        groups: dict[str, np.ndarray] = {}
        for state in ("normal", "hold_inhale", "hold_exhale"):
            vals = blocks.loc[blocks["state"] == state, col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 3:
                groups[state] = vals
        if len(groups) < 2:
            main_rows.append(
                {
                    "endpoint": human,
                    "column": col,
                    "test": "недостаточно данных",
                    "n_groups": len(groups),
                    "p_value": np.nan,
                }
            )
            continue
        normality = {s: normality_test(v) for s, v in groups.items()}
        all_normal = all(v["p_value"] > 0.05 for v in normality.values() if np.isfinite(v["p_value"]))
        try:
            lev_stat, lev_p = stats.levene(*groups.values(), center="median")
        except Exception:
            lev_stat, lev_p = np.nan, np.nan
        n_total = sum(len(v) for v in groups.values())
        k = len(groups)

        pairwise_done = False
        if all_normal and np.isfinite(lev_p) and lev_p > 0.05 and k >= 2:
            stat, p, tukey_df = _anova_with_tukey(list(groups.values()), list(groups.keys()))
            test = "one-way ANOVA"
            effect = _eta_squared(list(groups.values()))
            effect_name = "eta²"
            if tukey_df is not None:
                tukey_df["endpoint"] = human
                tukey_df["label_a"] = tukey_df["group_a"].map(lambda s: labels.get(s, s))
                tukey_df["label_b"] = tukey_df["group_b"].map(lambda s: labels.get(s, s))
                tukey_df["n_a"] = tukey_df["group_a"].map(lambda s: int(len(groups[s])))
                tukey_df["n_b"] = tukey_df["group_b"].map(lambda s: int(len(groups[s])))
                tukey_df["cliffs_delta"] = [
                    cliffs_delta(groups[a], groups[b])
                    for a, b in zip(tukey_df["group_a"], tukey_df["group_b"])
                ]
                tukey_df["p_holm"] = tukey_df["p_value"]  # Tukey уже учитывает множественность
                tukey_df["correction"] = "Tukey HSD"
                pair_frames.append(tukey_df)
                pairwise_done = True
        else:
            stat, p = stats.kruskal(*groups.values())
            test = "Kruskal-Wallis"
            effect = _epsilon_squared(float(stat), n_total, k)
            effect_name = "epsilon²"

        # Парные сравнения Манна–Уитни, если ANOVA/Tukey не применялись
        if not pairwise_done:
            pairwise = _pairwise_mannwhitney(groups, labels)
            if len(pairwise):
                pairwise["endpoint"] = human
                pair_frames.append(pairwise)

        main_rows.append(
            {
                "endpoint": human,
                "column": col,
                "test": test,
                "n_groups": k,
                "n_blocks": n_total,
                "statistic": float(stat),
                "p_value": float(p),
                "effect_size": effect,
                "effect_size_name": effect_name,
                "all_groups_normal_p_gt_0.05": bool(all_normal),
                "levene_p": float(lev_p),
            }
        )
        diagnostics[col] = {
            "normality": normality,
            "levene_statistic": float(lev_stat),
            "levene_p": float(lev_p),
            "group_n": {s: int(len(v)) for s, v in groups.items()},
        }

    main = pd.DataFrame(main_rows)
    if len(main):
        valid = main["p_value"].notna()
        main["p_holm_endpoints"] = np.nan
        if valid.any():
            main.loc[valid, "p_holm_endpoints"] = holm_correction(main.loc[valid, "p_value"].to_numpy())
    pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    if len(pairs) and "p_holm" not in pairs.columns:
        # Tukey уже содержит скорректированные p; для Манна–Уитни p_holm есть
        pairs["p_holm"] = pairs["p_value"]
    return main, pairs, diagnostics


def friedman_sensitivity(
    blocks: pd.DataFrame,
    labels: dict[str, str],
    endpoints: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Чувствительный анализ Фридмана на усечённых совпадающих блоках.

    Блоки не являются истинно совпадающими по времени (состояния идут
    последовательно), поэтому результат носит вспомогательный характер.
    """
    if endpoints is None:
        endpoints = {
            "hr_mean_bpm": "ЧСС, уд/мин",
            "sv1_mean_ml": "УО Кубичек, мл",
            "sv2_mean_ml": "УО амплитудный, мл",
        }
    rows = []
    for col, human in endpoints.items():
        if col not in blocks.columns:
            continue
        series = {}
        for state in ("normal", "hold_inhale", "hold_exhale"):
            sub = blocks[blocks["state"] == state].sort_values("block_id")
            vals = sub[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 3:
                series[state] = vals
        if len(series) < 3:
            continue
        n = min(len(v) for v in series.values())
        if n < 3:
            continue
        arrays = [series[s][:n] for s in ("normal", "hold_inhale", "hold_exhale")]
        stat, p = stats.friedmanchisquare(*arrays)
        # Кендалл W
        k, m = 3, n
        w = float(stat / (m * (k - 1))) if m > 0 else np.nan
        rows.append(
            {
                "endpoint": human,
                "column": col,
                "test": "Friedman (усечённые блоки)",
                "n_blocks_per_state": n,
                "statistic": float(stat),
                "p_value": float(p),
                "kendall_w": w,
                "note": "Блоки не совпадают по времени; вспомогательный анализ",
            }
        )
    return pd.DataFrame(rows)


def cycle_level_sensitivity(
    cycles: pd.DataFrame,
    labels: dict[str, str],
    endpoints: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Тесты на уровне циклов (с оговоркой о псевдоповторности)."""
    if endpoints is None:
        endpoints = {
            "hr_bpm": "ЧСС, уд/мин",
            "sv1_ml": "УО Кубичек, мл",
            "sv2_ml": "УО амплитудный, мл",
        }
    clean = cycles[cycles["quality"]]
    rows = []
    for col, human in endpoints.items():
        if col not in clean.columns:
            continue
        groups = {}
        for state in ("normal", "hold_inhale", "hold_exhale"):
            vals = clean.loc[clean["state"] == state, col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 3:
                groups[state] = vals
        if len(groups) < 2:
            continue
        stat, p = stats.kruskal(*groups.values())
        rows.append(
            {
                "endpoint": human,
                "column": col,
                "test": "Kruskal-Wallis (уровень циклов)",
                "comparison": "all",
                "n_cycles": int(sum(len(v) for v in groups.values())),
                "statistic": float(stat),
                "p_value": float(p),
                "p_holm": np.nan,
                "effect_size": np.nan,
                "effect_size_name": "—",
                "note": "Циклы зависимы; результат не использовать как основной",
            }
        )
        pairwise = _pairwise_mannwhitney(groups, labels)
        for _, row in pairwise.iterrows():
            rows.append(
                {
                    "endpoint": human,
                    "column": col,
                    "test": "Mann-Whitney (уровень циклов)",
                    "comparison": f"{row['group_a']} vs {row['group_b']}",
                    "n_cycles": int(row["n_a"] + row["n_b"]),
                    "statistic": float(row["statistic"]),
                    "p_value": float(row["p_value"]),
                    "p_holm": float(row["p_holm"]),
                    "effect_size": float(row["cliffs_delta"]),
                    "effect_size_name": "Cliff's delta",
                    "note": "Циклы зависимы; результат не использовать как основной",
                }
            )
    return pd.DataFrame(rows)


def paired_maneuver_tests(maneuvers: pd.DataFrame) -> pd.DataFrame:
    """Парные сравнения «задержка vs локальный фон» по маневрам."""
    rows = []
    for state in ("hold_inhale", "hold_exhale"):
        sub = maneuvers[maneuvers["state"] == state]
        for endpoint, label in (
            ("hr", "ЧСС, уд/мин"),
            ("sv1", "УО Кубичек, мл"),
            ("sv2", "УО амплитудный, мл"),
            ("te", "te, с"),
        ):
            hold_col = f"{endpoint}_hold_mean"
            local_col = f"{endpoint}_local_mean"
            if hold_col not in sub.columns or local_col not in sub.columns:
                continue
            hold = sub[hold_col].to_numpy(dtype=float)
            local = sub[local_col].to_numpy(dtype=float)
            mask = np.isfinite(hold) & np.isfinite(local)
            hold, local = hold[mask], local[mask]
            if len(hold) < 2:
                continue
            try:
                stat, p = stats.wilcoxon(hold, local, alternative="two-sided")
            except Exception:
                stat, p = np.nan, np.nan
            diff = hold - local
            rows.append(
                {
                    "state": state,
                    "endpoint": label,
                    "n_maneuvers": int(len(hold)),
                    "mean_hold": float(np.mean(hold)),
                    "mean_local": float(np.mean(local)),
                    "mean_difference": float(np.mean(diff)),
                    "sd_difference": float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan,
                    "wilcoxon_statistic": float(stat),
                    "p_value": float(p),
                    "note": "Парные маневры; малая выборка, результат ориентировочный",
                }
            )
    return pd.DataFrame(rows)


def correlation_analysis(cycles: pd.DataFrame) -> pd.DataFrame:
    """Связь ЧСС–УО и временной тренд."""
    clean = cycles[cycles["quality"]]
    if len(clean) < 10:
        return pd.DataFrame()
    rows = []
    for name, group in [("all", clean)] + list(clean.groupby("state")):
        if len(group) < 10:
            continue
        rho, p = stats.spearmanr(group["hr_bpm"], group["sv1_ml"], nan_policy="omit")
        rows.append(
            {
                "subset": name,
                "n": int(len(group)),
                "spearman_hr_sv1": float(rho),
                "p_value_hr_sv1": float(p),
                "spearman_time_sv1": float(stats.spearmanr(group["t_r_s"], group["sv1_ml"], nan_policy="omit")[0]),
                "p_value_time_sv1": float(stats.spearmanr(group["t_r_s"], group["sv1_ml"], nan_policy="omit")[1]),
            }
        )
    return pd.DataFrame(rows)


def save_statistics(
    main: pd.DataFrame,
    pairs: pd.DataFrame,
    friedman: pd.DataFrame,
    cycle_level: pd.DataFrame,
    paired: pd.DataFrame,
    correlations: pd.DataFrame,
    diagnostics: dict[str, Any],
    out_dir: str,
) -> None:
    from pathlib import Path
    import json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    main.to_csv(out / "statistical_tests.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(out / "pairwise_comparisons.csv", index=False, encoding="utf-8-sig")
    friedman.to_csv(out / "friedman_sensitivity.csv", index=False, encoding="utf-8-sig")
    cycle_level.to_csv(out / "cycle_level_tests.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(out / "maneuver_paired_tests.csv", index=False, encoding="utf-8-sig")
    correlations.to_csv(out / "correlations.csv", index=False, encoding="utf-8-sig")
    with (out / "statistics_diagnostics.json").open("w", encoding="utf-8") as fh:
        json.dump(diagnostics, fh, ensure_ascii=False, indent=2, default=float)
    LOGGER.info("Статистические таблицы сохранены в %s", out)
