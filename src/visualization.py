"""Автоматическая визуализация результатов.

Все графики сохраняются в results/figures. Полные записи прореживаются
конвертом min/max, чтобы не терять пики; для морфологии дополнительно
строятся увеличенные фрагменты.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import savgol_filter

from .signal_processing import butter_sos, filter_frequency_response, spectrum

LOGGER = logging.getLogger(__name__)


def setup_style(cfg: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": int(cfg["visualization"].get("dpi", 160)),
            "font.family": cfg["visualization"].get("font_family", "DejaVu Sans"),
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.fontsize": 8,
            "legend.framealpha": 0.9,
            "figure.autolayout": False,
        }
    )


def _save(fig: plt.Figure, name: str, ctx: dict[str, Any]) -> Path:
    out = Path(ctx["cfg"]["_figures_path"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Рисунок сохранён: %s", path.name)
    return path


def _envelope_idx(y: np.ndarray, max_points: int = 18000) -> np.ndarray:
    """Индексы min/max по бинам для компактного отображения длинных рядов."""
    y = np.asarray(y)
    n = len(y)
    if n <= max_points:
        return np.arange(n)
    n_bins = max(2, max_points // 2)
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    idx: list[int] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = y[a:b]
        if not np.all(np.isfinite(seg)):
            seg = np.nan_to_num(seg, nan=0.0)
        idx.append(a + int(np.argmin(seg)))
        idx.append(a + int(np.argmax(seg)))
    return np.unique(np.asarray(idx, dtype=int))


def _zoom_slice(time_s: np.ndarray, center_s: float, window_s: float) -> slice:
    a = max(0.0, center_s - window_s / 2.0)
    b = min(float(time_s[-1]), center_s + window_s / 2.0)
    i = int(np.searchsorted(time_s, a, side="left"))
    j = int(np.searchsorted(time_s, b, side="right"))
    return slice(i, max(i + 2, j))


def _state_spans(
    ax: plt.Axes,
    states: dict[str, list[list[float]]],
    labels: dict[str, str],
    colors: dict[str, str],
    alpha: float = 0.10,
) -> None:
    seen: set[str] = set()
    for state in ("normal", "hold_inhale", "hold_exhale"):
        for a, b in states.get(state, []):
            ax.axvspan(
                float(a),
                float(b),
                color=colors.get(state, "#cccccc"),
                alpha=alpha,
                lw=0,
                label=labels.get(state, state) if state not in seen else None,
            )
            seen.add(state)


def _state_legend(
    labels: dict[str, str], colors: dict[str, str]
) -> list[Patch]:
    return [
        Patch(facecolor=colors.get(s, "#cccccc"), alpha=0.45, label=labels.get(s, s))
        for s in ("normal", "hold_inhale", "hold_exhale")
    ]


def _rolling_median(
    t: np.ndarray, y: np.ndarray, window_s: float = 30.0, grid_step_s: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) == 0:
        return np.array([]), np.array([])
    order = np.argsort(t)
    t, y = t[order], y[order]
    grid = np.arange(float(t[0]), float(t[-1]) + grid_step_s, grid_step_s)
    out = np.full(len(grid), np.nan)
    for k, g in enumerate(grid):
        a = np.searchsorted(t, g - window_s / 2.0, side="left")
        b = np.searchsorted(t, g + window_s / 2.0, side="right")
        if b - a >= 3:
            out[k] = float(np.median(y[a:b]))
    return grid, out


def _state_mean_segments(
    ax: plt.Axes,
    cycles: pd.DataFrame,
    states: dict[str, list[list[float]]],
    value_col: str,
    colors: dict[str, str],
    label_prefix: str = "",
    lw: float = 2.0,
) -> None:
    """Горизонтальные отрезки средних значений внутри каждого интервала."""
    for state in ("normal", "hold_inhale", "hold_exhale"):
        for a, b in states.get(state, []):
            m = (
                (cycles["t_r_s"] >= a)
                & (cycles["t_next_s"] <= b)
                & (cycles["quality"])
            )
            if m.sum() < 2:
                continue
            val = float(np.nanmean(cycles.loc[m, value_col]))
            ax.plot(
                [a, b],
                [val, val],
                color=colors.get(state, "#333333"),
                lw=lw,
                alpha=0.9,
                solid_capstyle="butt",
                label=None,
            )


def _ecg_mv(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float) * 1000.0


def _axes_time(ax: plt.Axes) -> None:
    ax.set_xlabel("Время, с")


def _annotate_stats(
    ax: plt.Axes,
    text: str,
    loc: str = "upper right",
    fontsize: float = 8.0,
) -> None:
    props = dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="0.7")
    xy = {
        "upper right": (0.99, 0.98),
        "upper left": (0.01, 0.98),
        "lower right": (0.99, 0.02),
        "lower left": (0.01, 0.02),
    }.get(loc, (0.99, 0.98))
    ha = "right" if "right" in loc else "left"
    va = "top" if "upper" in loc else "bottom"
    ax.text(*xy, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize, bbox=props)


# ---------------------------------------------------------------------------
# 00. Обзор записи
# ---------------------------------------------------------------------------
def fig_overview(ctx: dict[str, Any]) -> None:
    cfg = ctx["cfg"]
    f = ctx["filtered"]
    t = f_resp_t = ctx["data"].time_s
    states, labels, colors = ctx["states"], ctx["labels"], ctx["colors"]
    idx = _envelope_idx(f.rheo_raw_mohm, int(cfg["visualization"]["overview_points"]))
    idx_b = _envelope_idx(f.base_raw_ohm, int(cfg["visualization"]["overview_points"]))
    idx_e = _envelope_idx(f.ecg_raw_v, int(cfg["visualization"]["overview_points"]))

    fig, axes = plt.subplots(4, 1, figsize=(17, 11), sharex=True)
    axes[0].plot(t[idx], f.rheo_raw_mohm[idx], lw=0.5, color="tab:blue")
    axes[0].set_ylabel("RHEO_1, мОм")
    axes[0].set_title("Обзор исходной записи (прореживание min/max; цветовые полосы — дыхательные состояния)")
    axes[1].plot(t[idx_b], f.base_raw_ohm[idx_b], lw=0.5, color="tab:orange")
    axes[1].set_ylabel("BASE_1, Ом")
    axes[2].plot(t[idx_e], _ecg_mv(f.ecg_raw_v[idx_e]), lw=0.4, color="tab:green")
    axes[2].set_ylabel("ECG, мВ")
    amp_t = f.resp_amp_time_s
    axes[3].plot(amp_t, f.resp_amp_mohm, lw=0.7, color="tab:purple")
    axes[3].set_ylabel("σ дыхания, мОм\n(5 с)")
    _axes_time(axes[3])
    for ax in axes:
        _state_spans(ax, states, labels, colors)
    axes[3].legend(handles=_state_legend(labels, colors), loc="upper right", ncol=3)
    fig.tight_layout()
    _save(fig, "fig00_overview", ctx)


# ---------------------------------------------------------------------------
# 01–06. Исходные и отфильтрованные каналы
# ---------------------------------------------------------------------------
def _two_panel_raw_filtered(
    t: np.ndarray,
    raw: np.ndarray,
    filtered: np.ndarray,
    ylabel: str,
    title: str,
    zoom_center: float,
    zoom_window: float,
    name: str,
    ctx: dict[str, Any],
    scale: float = 1.0,
    raw_color: str = "0.55",
    filt_color: str = "tab:blue",
    extra: tuple[np.ndarray, str, str] | None = None,
) -> None:
    idx = _envelope_idx(raw, int(ctx["cfg"]["visualization"]["overview_points"]))
    idxf = _envelope_idx(filtered, int(ctx["cfg"]["visualization"]["overview_points"]))
    z = _zoom_slice(t, zoom_center, zoom_window)
    fig, axes = plt.subplots(2, 1, figsize=(16, 7.5))
    axes[0].plot(t[idx], raw[idx] * scale, lw=0.45, color=raw_color, label="исходный")
    axes[0].plot(t[idxf], filtered[idxf] * scale, lw=0.55, color=filt_color, label="отфильтрованный")
    axes[0].set_ylabel(ylabel)
    axes[0].set_title(title)
    axes[0].legend(loc="upper right")
    axes[1].plot(t[z], raw[z] * scale, lw=0.8, color=raw_color, alpha=0.75, label="исходный")
    axes[1].plot(t[z], filtered[z] * scale, lw=1.4, color=filt_color, label="отфильтрованный")
    if extra is not None:
        ex, exlabel, excolor = extra
        axes[1].plot(t[z], ex[z] * scale, lw=1.0, color=excolor, label=exlabel)
    axes[1].set_ylabel(ylabel)
    _axes_time(axes[1])
    axes[1].set_title(f"Увеличение: {t[z][0]:.1f}–{t[z][-1]:.1f} с")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    _save(fig, name, ctx)


def _raw_panel(
    t: np.ndarray,
    raw: np.ndarray,
    ylabel: str,
    title: str,
    zoom_center: float,
    zoom_window: float,
    name: str,
    ctx: dict[str, Any],
    scale: float = 1.0,
    color: str = "tab:blue",
) -> None:
    idx = _envelope_idx(raw, int(ctx["cfg"]["visualization"]["overview_points"]))
    z = _zoom_slice(t, zoom_center, zoom_window)
    fig, axes = plt.subplots(2, 1, figsize=(16, 7.0))
    axes[0].plot(t[idx], raw[idx] * scale, lw=0.5, color=color, label="исходный сигнал")
    axes[0].set_ylabel(ylabel)
    axes[0].set_title(title)
    axes[0].legend(loc="upper right")
    axes[1].plot(t[z], raw[z] * scale, lw=1.0, color=color, label="исходный сигнал")
    axes[1].set_ylabel(ylabel)
    _axes_time(axes[1])
    axes[1].set_title(f"Увеличение: {t[z][0]:.1f}–{t[z][-1]:.1f} с")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    _save(fig, name, ctx)


def fig_raw_filtered_channels(ctx: dict[str, Any]) -> None:
    cfg = ctx["cfg"]
    f = ctx["filtered"]
    t = ctx["data"].time_s
    zoom = float(cfg["visualization"]["zoom_window_s"])
    center = 610.0

    _raw_panel(
        t, f.rheo_raw_mohm, "RHEO_1, мОм",
        "RHEO_1: исходный сигнал (ΔZ; дыхание + пульс)",
        center, zoom, "fig01_raw_rheo", ctx, color="tab:blue",
    )
    _two_panel_raw_filtered(
        t, f.rheo_raw_mohm, f.rheo_filtered_mohm,
        "RHEO_1, мОм", "RHEO_1: удаление дыхательного дрейфа (ФВЧ 0.55 Гц) и ВЧ-шума (ФНЧ 20 Гц)",
        center, zoom, "fig02_filtered_rheo", ctx,
        raw_color="0.65", filt_color="tab:blue",
        extra=(f.rheo_resp_mohm, "дыхательная составляющая", "tab:purple"),
    )
    _raw_panel(
        t, f.base_raw_ohm, "BASE_1, Ом",
        "BASE_1: исходное базовое сопротивление Z0",
        center, zoom, "fig03_raw_base", ctx, color="tab:orange",
    )
    _two_panel_raw_filtered(
        t, f.base_raw_ohm, f.base_filtered_ohm,
        "BASE_1, Ом", "BASE_1: фильтрация ФНЧ 2 Гц; Z0 считается медианой на цикле",
        center, zoom, "fig04_filtered_base", ctx,
        raw_color="0.65", filt_color="tab:orange",
    )
    _raw_panel(
        t, _ecg_mv(f.ecg_raw_v), "ECG, мВ",
        "ECG_V: исходный сигнал",
        center, zoom, "fig05_raw_ecg", ctx, color="tab:green",
    )
    _two_panel_raw_filtered(
        t, _ecg_mv(f.ecg_raw_v), _ecg_mv(f.ecg_filtered_v),
        "ECG, мВ", "ECG_V: полосовая фильтрация 0.5–40 Гц (дрейф изолинии и ВЧ-помехи)",
        center, zoom, "fig06_filtered_ecg", ctx,
        raw_color="0.65", filt_color="tab:green",
    )


# ---------------------------------------------------------------------------
# 07. ЭКГ с R-зубцами
# ---------------------------------------------------------------------------
def fig_ecg_r_peaks(ctx: dict[str, Any]) -> None:
    f = ctx["filtered"]
    peaks = ctx["peaks"]
    t = ctx["data"].time_s
    idx = _envelope_idx(f.ecg_raw_v, int(ctx["cfg"]["visualization"]["overview_points"]))
    # Для полного обзора отмечаем каждый 8-й пик, чтобы не перегружать рисунок
    step = max(1, len(peaks) // 600)
    p_sel = peaks.indices[::step]
    fig, axes = plt.subplots(3, 1, figsize=(17, 11))
    axes[0].plot(t[idx], _ecg_mv(f.ecg_raw_v[idx]), lw=0.4, color="tab:green", alpha=0.8)
    axes[0].plot(t[p_sel], _ecg_mv(f.ecg_raw_v[p_sel]), "v", ms=2.2, color="tab:red", label="R-зубцы (прорежено для обзора)")
    axes[0].set_ylabel("ECG, мВ")
    axes[0].set_title(f"ЭКГ с отмеченными R-зубцами: всего {len(peaks)}; медиана ЧСС {peaks.diagnostics['median_hr_bpm']:.1f} уд/мин")
    axes[0].legend(loc="upper right")

    for ax, center in [(axes[1], 610.0), (axes[2], 1805.0)]:
        z = _zoom_slice(t, center, 20.0)
        ax.plot(t[z], _ecg_mv(f.ecg_raw_v[z]), lw=0.9, color="tab:green")
        m = (peaks.times_s >= t[z][0]) & (peaks.times_s <= t[z][-1])
        ax.plot(peaks.times_s[m], _ecg_mv(f.ecg_raw_v[peaks.indices[m]]), "v", ms=6, color="tab:red", label="R")
        for p in peaks.indices[m]:
            ax.annotate(
                f"{t[p]:.2f}", (t[p], _ecg_mv(f.ecg_raw_v[p])),
                textcoords="offset points", xytext=(0, 8), fontsize=6.5,
                rotation=90, ha="center",
            )
        ax.set_ylabel("ECG, мВ")
        ax.set_title(f"Проверка детекции: {t[z][0]:.0f}–{t[z][-1]:.0f} с ({int(m.sum())} пиков)")
        ax.legend(loc="upper right")
    _axes_time(axes[2])
    fig.tight_layout()
    _save(fig, "fig07_ecg_r_peaks", ctx)


# ---------------------------------------------------------------------------
# 08. ЧСС во времени
# ---------------------------------------------------------------------------
def fig_hr_timeseries(ctx: dict[str, Any]) -> None:
    cycles = ctx["cycles"]
    states, labels, colors = ctx["states"], ctx["labels"], ctx["colors"]
    stats_df = ctx["state_stats"]
    fig, ax = plt.subplots(figsize=(17, 5.5))
    ax.plot(cycles["t_r_s"], cycles["hr_bpm"], ".", ms=2.0, color="0.55", alpha=0.55, label="ЧСС по RR")
    grid, roll = _rolling_median(cycles["t_r_s"].to_numpy(), cycles["hr_bpm"].to_numpy(), 30.0)
    ax.plot(grid, roll, lw=1.6, color="tab:red", label="медиана за 30 с")
    _state_spans(ax, states, labels, colors)
    _state_mean_segments(ax, cycles.assign(quality=True), states, "hr_bpm", colors, lw=2.2)
    for _, row in stats_df.iterrows():
        if row["state"] in colors and np.isfinite(row.get("hr_mean", np.nan)):
            ax.axhline(row["hr_mean"], color=colors[row["state"]], lw=0.9, ls="--", alpha=0.7)
    ax.set_ylabel("ЧСС, уд/мин")
    ax.set_xlabel("Время, с")
    ax.set_title("ЧСС во времени; цветовые полосы — дыхательные состояния, пунктир — средние")
    ax.legend(handles=[*ax.get_legend_handles_labels()[0][:2], *_state_legend(labels, colors)], loc="upper right", ncol=2)
    txt = "\n".join(
        f"{row['state_label']}: {row['hr_mean']:.1f} ± {row['hr_sd']:.1f} уд/мин (n={row['n_quality']})"
        for _, row in stats_df.iterrows()
        if np.isfinite(row.get("hr_mean", np.nan))
    )
    _annotate_stats(ax, txt, "lower right")
    fig.tight_layout()
    _save(fig, "fig08_hr_timeseries", ctx)


# ---------------------------------------------------------------------------
# 09. Примеры кардиоциклов
# ---------------------------------------------------------------------------
def _cycle_example(
    ax_ecg: plt.Axes,
    ax_dz: plt.Axes,
    ax_dzdt: plt.Axes,
    row: pd.Series,
    ctx: dict[str, Any],
    show_legend: bool = False,
) -> None:
    f = ctx["filtered"]
    kb = ctx["kubicek"]
    fs = f.fs_hz
    p = int(row["peak_index"])
    pre = int(round(0.20 * fs))
    post = int(round(0.55 * fs))
    a, b = max(0, p - pre), min(len(f.ecg_filtered_v), p + post)
    t_rel = (np.arange(a, b) - p) / fs
    ecg = _ecg_mv(f.ecg_filtered_v[a:b])
    dz = (kb.dz_ohm[a:b] * 1000.0) if kb.dz_ohm is not None else f.rheo_filtered_mohm[a:b]
    dzdt = (kb.drdt_ohm_s[a:b] * 1000.0) if kb.drdt_ohm_s is not None else np.zeros_like(dz)
    ax_ecg.plot(t_rel, ecg, color="tab:green", lw=1.0, label="ЭКГ")
    ax_dz.plot(t_rel, dz, color="tab:blue", lw=1.2, label="ΔZ")
    ax_dzdt.plot(t_rel, dzdt, color="tab:brown", lw=1.0, label="dZ/dt")
    b_off = float(row["b_offset_s"])
    x_off = float(row["x_offset_s"])
    for ax in (ax_dz, ax_dzdt):
        ax.axvline(b_off, color="tab:green", ls="--", lw=0.8, label="B")
        ax.axvline(x_off, color="tab:red", ls="--", lw=0.8, label="X")
    ax_ecg.axvline(0.0, color="k", ls=":", lw=0.8, label="R")
    if show_legend:
        for ax in (ax_ecg, ax_dz, ax_dzdt):
            ax.legend(loc="upper right", fontsize=6.5)
    ax_ecg.set_ylabel("ECG, мВ")
    ax_dz.set_ylabel("ΔZ, мОм")
    ax_dzdt.set_ylabel("dZ/dt, мОм/с")
    ax_ecg.set_title(
        f"{row['state_label'] if 'state_label' in row else row['state']} | "
        f"t={row['t_r_s']:.0f} с | te={row['te_s']*1000:.0f} мс",
        fontsize=8.5,
    )
    ax_dz.set_xlabel("Время от R, с")


def fig_cycle_examples(ctx: dict[str, Any]) -> None:
    cycles = ctx["cycles"].copy()
    if "state_label" not in cycles.columns:
        cycles["state_label"] = cycles["state"]
    clean = cycles[cycles["quality"]]
    if len(clean) < 6:
        LOGGER.warning("Недостаточно циклов для примеров")
        return
    # По два примера из каждого состояния, ближайшие к медиане SV
    chosen = []
    for state in ("normal", "hold_inhale", "hold_exhale"):
        sub = clean[clean["state"] == state]
        if len(sub) == 0:
            continue
        med = sub["sv1_ml"].median()
        sub = sub.assign(_d=(sub["sv1_ml"] - med).abs()).sort_values("_d").head(2)
        chosen.append(sub)
    chosen_df = pd.concat(chosen).head(6)
    fig, axes = plt.subplots(len(chosen_df), 3, figsize=(15, 2.4 * len(chosen_df)), sharex="col")
    if len(chosen_df) == 1:
        axes = np.atleast_2d(axes)
    for i, (_, row) in enumerate(chosen_df.iterrows()):
        _cycle_example(axes[i, 0], axes[i, 1], axes[i, 2], row, ctx, show_legend=(i == 0))
    axes[0, 0].set_title("ЭКГ (0.5–40 Гц)")
    axes[0, 1].set_title("ΔZ (0.55–20 Гц); B и X")
    axes[0, 2].set_title("dZ/dt; B и X")
    fig.suptitle("Примеры отдельных сердечных циклов", y=1.002)
    fig.tight_layout()
    _save(fig, "fig09_cycle_examples", ctx)


# ---------------------------------------------------------------------------
# 10. Наложение циклов
# ---------------------------------------------------------------------------
def fig_cycle_overlay(ctx: dict[str, Any]) -> None:
    kb = ctx["kubicek"]
    f = ctx["filtered"]
    cycles = ctx["cycles"]
    labels, colors = ctx["labels"], ctx["colors"]
    fs = f.fs_hz
    clean = cycles[cycles["quality"]]
    if len(clean) < 5:
        return
    rng = np.random.default_rng(int(ctx["cfg"].get("random_seed", 0)))
    sample = clean.sample(min(80, len(clean)), random_state=int(rng.integers(0, 10**6)))
    pre, post = int(0.20 * fs), int(0.60 * fs)
    t_rel = np.arange(-pre, post) / fs
    dz_all, dr_all = [], []
    for p in sample["peak_index"].astype(int):
        if p - pre < 0 or p + post > len(f.rheo_filtered_mohm):
            continue
        dz = f.rheo_filtered_mohm[p - pre : p + post].astype(float)
        dz = dz - dz[pre]  # базовая линия в момент R
        dr = kb.drdt_ohm_s[p - pre : p + post] if kb.drdt_ohm_s is not None else np.zeros_like(dz)
        dz_all.append(dz)
        dr_all.append(dr)
    if not dz_all:
        return
    dz_all = np.stack(dz_all)
    dr_all = np.stack(dr_all)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for row in dz_all:
        axes[0].plot(t_rel, row, color="0.65", lw=0.45, alpha=0.55)
    axes[0].plot(t_rel, np.mean(dz_all, axis=0), color="tab:blue", lw=2.0, label="среднее")
    axes[0].fill_between(
        t_rel,
        np.percentile(dz_all, 10, axis=0),
        np.percentile(dz_all, 90, axis=0),
        color="tab:blue", alpha=0.15, label="10–90%",
    )
    axes[0].axvline(0, color="k", ls=":", lw=0.8)
    axes[0].set_xlabel("Время от R, с")
    axes[0].set_ylabel("ΔZ, мОм")
    axes[0].set_title(f"Наложение {len(dz_all)} циклов ΔZ")
    axes[0].legend(loc="upper right")

    for state in ("normal", "hold_inhale", "hold_exhale"):
        sub = clean[clean["state"] == state]
        if len(sub) < 3:
            continue
        vals = []
        for p in sub["peak_index"].astype(int).head(60):
            if p - pre < 0 or p + post > len(f.rheo_filtered_mohm):
                continue
            x = f.rheo_filtered_mohm[p - pre : p + post].astype(float)
            vals.append(x - x[pre])
        if len(vals) >= 3:
            vals = np.stack(vals)
            axes[1].plot(t_rel, np.mean(vals, axis=0), lw=1.6, color=colors[state], label=labels[state])
            axes[1].fill_between(
                t_rel, np.percentile(vals, 25, axis=0), np.percentile(vals, 75, axis=0),
                color=colors[state], alpha=0.10,
            )
    axes[1].axvline(0, color="k", ls=":", lw=0.8)
    axes[1].set_xlabel("Время от R, с")
    axes[1].set_ylabel("ΔZ, мОм")
    axes[1].set_title("Средняя форма ΔZ по состояниям (25–75%)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig10_cycle_overlay", ctx)


def _quality_cycles(ctx: dict[str, Any]) -> pd.DataFrame:
    return ctx["cycles"][ctx["cycles"]["quality"]]


# ---------------------------------------------------------------------------
# 11. УО во времени
# ---------------------------------------------------------------------------
def fig_sv_timeseries(ctx: dict[str, Any]) -> None:
    cycles = ctx["cycles"]
    states, labels, colors = ctx["states"], ctx["labels"], ctx["colors"]
    stats_df = ctx["state_stats"]
    fig, axes = plt.subplots(2, 1, figsize=(17, 8.5), sharex=True)
    ax = axes[0]
    ax.plot(cycles["t_r_s"], cycles["sv1_ml"], ".", ms=2.0, color="0.55", alpha=0.5, label="SV1, все циклы")
    q = cycles["quality"]
    ax.plot(cycles.loc[q, "t_r_s"], cycles.loc[q, "sv1_ml"], ".", ms=2.1, color="tab:blue", alpha=0.55, label="SV1, качественные")
    grid, roll = _rolling_median(cycles.loc[q, "t_r_s"].to_numpy(), cycles.loc[q, "sv1_ml"].to_numpy(), 30.0)
    ax.plot(grid, roll, lw=1.6, color="tab:red", label="медиана SV1 за 30 с")
    _state_spans(ax, states, labels, colors)
    _state_mean_segments(ax, cycles, states, "sv1_ml", colors, lw=2.0)
    ax.set_ylabel("УО, мл (L = %.1f см)" % float(ctx["cfg"]["kubicek"]["L_cm"]))
    ax.set_title("Ударный объём по методу Кубичека во времени")
    # Ограничиваем шкалу центральными 99%, чтобы был виден основной диапазон;
    # экстремальные циклы видны на fig13/fig23.
    if q.sum() >= 10:
        lo, hi = np.nanpercentile(cycles.loc[q, "sv1_ml"], [0.5, 99.5])
        pad = max(2.0, 0.12 * (hi - lo))
        ax.set_ylim(max(0.0, lo - pad), hi + pad)
    ax.legend(handles=[*ax.get_legend_handles_labels()[0][:3], *_state_legend(labels, colors)], loc="upper right", ncol=2)
    ax.text(
        0.01, 0.02, "Шкала ограничена центральными 99.5%; выбросы — в fig13/fig23",
        transform=ax.transAxes, fontsize=7, color="0.35",
    )

    ax = axes[1]
    ax.plot(cycles["t_r_s"], cycles["te_s"] * 1000.0, ".", ms=1.8, color="0.55", alpha=0.45, label="все циклы")
    ax.plot(cycles.loc[q, "t_r_s"], cycles.loc[q, "te_s"] * 1000.0, ".", ms=1.9, color="tab:purple", alpha=0.55, label="качественные")
    grid, roll = _rolling_median(cycles.loc[q, "t_r_s"].to_numpy(), (cycles.loc[q, "te_s"] * 1000).to_numpy(), 30.0)
    ax.plot(grid, roll, lw=1.4, color="tab:red", label="медиана te за 30 с")
    _state_spans(ax, states, labels, colors)
    ax.set_ylabel("te, мс")
    ax.set_xlabel("Время, с")
    if q.sum() >= 10:
        lo, hi = np.nanpercentile(cycles.loc[q, "te_s"] * 1000.0, [0.5, 99.5])
        pad = max(5.0, 0.12 * (hi - lo))
        ax.set_ylim(max(0.0, lo - pad), hi + pad)
    ax.legend(loc="upper right", ncol=3)
    txt = "\n".join(
        f"{r['state_label']}: SV {r['sv1_mean']:.1f} ± {r['sv1_sd']:.1f} мл (n={r['n_quality']})"
        for _, r in stats_df.iterrows() if np.isfinite(r.get("sv1_mean", np.nan))
    )
    _annotate_stats(axes[0], txt, "lower right", 7.8)
    fig.tight_layout()
    _save(fig, "fig11_sv_timeseries", ctx)


# ---------------------------------------------------------------------------
# 12. Сравнение двух методов
# ---------------------------------------------------------------------------
def fig_method_comparison(ctx: dict[str, Any]) -> None:
    clean = _quality_cycles(ctx)
    comp = ctx["comparison"]
    if len(clean) < 5:
        return
    sv1 = clean["sv1_ml"].to_numpy()
    sv2 = clean["sv2_ml"].to_numpy()
    diff = sv1 - sv2
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_low, loa_high = mean_diff - 1.96 * sd_diff, mean_diff + 1.96 * sd_diff

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    ax = axes[0]
    ax.scatter(sv2, sv1, s=7, alpha=0.35, color="tab:blue", edgecolors="none")
    lo = min(np.nanmin(sv1), np.nanmin(sv2))
    hi = max(np.nanmax(sv1), np.nanmax(sv2))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
    ax.set_xlabel("SV2, амплитудный метод, мл")
    ax.set_ylabel("SV1, Кубичек, мл")
    ax.set_title("Сопоставление методов")
    ax.legend(loc="upper left")
    _annotate_stats(
        ax,
        f"n={len(clean)}\nr={comp.get('pearson_r', np.nan):.3f}\n"
        f"медиана SV1/SV2={comp.get('median_ratio_sv1_sv2', np.nan):.2f}",
        "lower right",
    )

    ax = axes[1]
    ax.scatter((sv1 + sv2) / 2.0, diff, s=7, alpha=0.35, color="tab:purple", edgecolors="none")
    ax.axhline(mean_diff, color="tab:red", lw=1.2, label=f"средняя разница {mean_diff:.2f} мл")
    ax.axhline(loa_low, color="0.4", ls="--", lw=0.9, label=f"LoA {loa_low:.1f} … {loa_high:.1f}")
    ax.axhline(loa_high, color="0.4", ls="--", lw=0.9)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Среднее SV1 и SV2, мл")
    ax.set_ylabel("SV1 − SV2, мл")
    ax.set_title("Bland–Altman")
    ax.legend(loc="upper right")

    ax = axes[2]
    ratio = sv1 / sv2
    ratio = ratio[np.isfinite(ratio)]
    ax.hist(ratio, bins=50, color="tab:green", alpha=0.75, edgecolor="white")
    ax.axvline(float(np.median(ratio)), color="tab:red", lw=1.2, label=f"медиана {np.median(ratio):.2f}")
    ax.axvline(1.0, color="k", ls="--", lw=0.8, label="1.0")
    ax.set_xlabel("SV1 / SV2")
    ax.set_ylabel("Число циклов")
    ax.set_title("Отношение методов")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig12_method_comparison", ctx)


# ---------------------------------------------------------------------------
# 13. Распределение УО
# ---------------------------------------------------------------------------
def fig_sv_distribution(ctx: dict[str, Any]) -> None:
    clean = _quality_cycles(ctx)
    if len(clean) < 5:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    for col, color, label in [
        ("sv1_ml", "tab:blue", "SV1, Кубичек"),
        ("sv2_ml", "tab:green", "SV2, амплитудный"),
    ]:
        x = clean[col].to_numpy()
        ax.hist(x, bins=45, density=True, alpha=0.38, color=color, label=f"{label}: n={len(x)}")
        ax.axvline(float(np.mean(x)), color=color, lw=1.4, ls="-")
        ax.axvline(float(np.median(x)), color=color, lw=1.2, ls="--")
        ax.text(
            0.99, 0.62 if col == "sv1_ml" else 0.48,
            f"{label}: среднее {np.mean(x):.1f}, медиана {np.median(x):.1f}, СКО {np.std(x, ddof=1):.1f} мл",
            transform=ax.transAxes, ha="right", fontsize=8,
            color=color,
        )
    ax.set_xlabel("Ударный объём, мл")
    ax.set_ylabel("Плотность вероятности")
    ax.set_title("Распределение УО: сплошная линия — среднее, штриховая — медиана")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig13_sv_distribution", ctx)


# ---------------------------------------------------------------------------
# 14. Полная запись с дыхательными состояниями
# ---------------------------------------------------------------------------
def fig_respiration_states(ctx: dict[str, Any]) -> None:
    f = ctx["filtered"]
    t = ctx["data"].time_s
    states, labels, colors = ctx["states"], ctx["labels"], ctx["colors"]
    cfg = ctx["cfg"]
    idx_r = _envelope_idx(f.rheo_filtered_mohm, int(cfg["visualization"]["overview_points"]))
    idx_b = _envelope_idx(f.base_filtered_ohm, int(cfg["visualization"]["overview_points"]))
    fig, axes = plt.subplots(3, 1, figsize=(18, 11), sharex=True)
    axes[0].plot(t[idx_r], f.rheo_filtered_mohm[idx_r], lw=0.45, color="tab:blue")
    axes[0].set_ylabel("RHEO_1 (0.55–20 Гц), мОм")
    axes[0].set_title("Полная запись: дыхательные состояния и кардиогенная составляющая")
    axes[1].plot(t[idx_b], f.base_filtered_ohm[idx_b], lw=0.55, color="tab:orange")
    axes[1].set_ylabel("BASE_1 (ФНЧ 2 Гц), Ом")
    axes[2].plot(f.resp_amp_time_s, f.resp_amp_mohm, lw=0.8, color="tab:purple")
    thr = float(cfg["respiration"].get("auto_hold_threshold_mohm", 15.0))
    axes[2].axhline(thr, color="tab:red", ls="--", lw=0.9, label=f"порог {thr:.0f} мОм")
    axes[2].set_ylabel("σ дыхания, мОм (5 с)")
    axes[2].set_xlabel("Время, с")
    axes[2].legend(loc="upper right")
    for ax in axes:
        _state_spans(ax, states, labels, colors, alpha=0.13)
    axes[0].legend(handles=_state_legend(labels, colors), loc="upper right", ncol=3)
    # Подписи интервалов
    for state in ("hold_inhale", "hold_exhale"):
        for a, b in states.get(state, []):
            axes[2].text(
                (a + b) / 2, thr * 0.55, "И" if state == "hold_inhale" else "В",
                ha="center", va="center", fontsize=8, color=colors[state],
                fontweight="bold",
            )
    fig.tight_layout()
    _save(fig, "fig14_respiration_states", ctx)


def fig_respiration_zoom(ctx: dict[str, Any]) -> None:
    """Увеличенные фрагменты задержек после вдоха и после выдоха."""
    f = ctx["filtered"]
    t = ctx["data"].time_s
    labels, colors = ctx["labels"], ctx["colors"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    panels = [
        (axes[0, 0], "hold_inhale", 1750.0, 1850.0, "Задержка после вдоха"),
        (axes[0, 1], "hold_exhale", 1515.0, 1610.0, "Задержка после выдоха"),
    ]
    for ax, state, a, b, title in panels:
        z = _zoom_slice(t, (a + b) / 2, b - a)
        ax.plot(t[z], f.rheo_filtered_mohm[z], lw=0.8, color="tab:blue", label="RHEO 0.55–20 Гц")
        ax.set_ylabel("RHEO, мОм")
        ax.set_title(title)
        for (x1, x2) in ctx["states"].get(state, []):
            if x2 >= a and x1 <= b:
                ax.axvspan(max(a, x1), min(b, x2), color=colors[state], alpha=0.20, lw=0, label=labels[state])
        ax.legend(loc="upper right", fontsize=7)
        ax.set_xlabel("Время, с")
    panels2 = [
        (axes[1, 0], "hold_inhale", 1750.0, 1850.0, "BASE_1 и задержка после вдоха"),
        (axes[1, 1], "hold_exhale", 1515.0, 1610.0, "BASE_1 и задержка после выдоха"),
    ]
    for ax, state, a, b, title in panels2:
        z = _zoom_slice(t, (a + b) / 2, b - a)
        ax.plot(t[z], f.base_filtered_ohm[z], lw=0.9, color="tab:orange", label="BASE_1 (2 Гц)")
        ax.set_ylabel("BASE_1, Ом")
        ax.set_xlabel("Время, с")
        ax.set_title(title)
        for (x1, x2) in ctx["states"].get(state, []):
            if x2 >= a and x1 <= b:
                ax.axvspan(max(a, x1), min(b, x2), color=colors[state], alpha=0.20, lw=0)
        ax.legend(loc="upper right", fontsize=7)
    fig.suptitle("Увеличенные фрагменты: глубокий вдох/выдох и задержка дыхания")
    fig.tight_layout()
    _save(fig, "fig14b_respiration_zoom", ctx)


# ---------------------------------------------------------------------------
# 15–16. ЧСС и УО по состояниям
# ---------------------------------------------------------------------------
def _state_scatter(
    ctx: dict[str, Any],
    col: str,
    ylabel: str,
    title: str,
    name: str,
) -> None:
    clean = _quality_cycles(ctx)
    states, labels, colors = ctx["states"], ctx["labels"], ctx["colors"]
    stats_df = ctx["state_stats"]
    fig, ax = plt.subplots(figsize=(17, 5.8))
    for state in ("normal", "hold_inhale", "hold_exhale"):
        sub = clean[clean["state"] == state]
        if len(sub) == 0:
            continue
        ax.plot(sub["t_r_s"], sub[col], ".", ms=2.3, alpha=0.55, color=colors[state], label=None)
    _state_spans(ax, states, labels, colors, alpha=0.07)
    _state_mean_segments(ax, clean, states, col, colors, lw=2.0)
    # Средние и СКО текстом
    lines = []
    for _, r in stats_df.iterrows():
        if r["state"] not in colors:
            continue
        mean = r.get("hr_mean" if col == "hr_bpm" else "sv1_mean", np.nan)
        sd = r.get("hr_sd" if col == "hr_bpm" else "sv1_sd", np.nan)
        if np.isfinite(mean):
            lines.append(f"{r['state_label']}: {mean:.1f} ± {sd:.1f} (n={r['n_quality']})")
            ax.axhline(mean, color=colors[r["state"]], ls="--", lw=0.8, alpha=0.65)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Время, с")
    ax.set_title(title)
    ax.legend(handles=_state_legend(labels, colors), loc="upper right", ncol=3)
    _annotate_stats(ax, "\n".join(lines), "lower right", 7.8)
    fig.tight_layout()
    _save(fig, name, ctx)


def fig_hr_states(ctx: dict[str, Any]) -> None:
    _state_scatter(
        ctx, "hr_bpm", "ЧСС, уд/мин",
        "ЧСС в трёх дыхательных состояниях (качественные циклы)",
        "fig15_hr_states",
    )


def fig_sv_states(ctx: dict[str, Any]) -> None:
    clean = _quality_cycles(ctx)
    states, labels, colors = ctx["states"], ctx["labels"], ctx["colors"]
    fig, axes = plt.subplots(2, 1, figsize=(17, 9), sharex=True)
    for ax, col, ylabel in [
        (axes[0], "sv1_ml", "SV1 (Кубичек), мл"),
        (axes[1], "sv2_ml", "SV2 (амплитудный), мл"),
    ]:
        for state in ("normal", "hold_inhale", "hold_exhale"):
            sub = clean[clean["state"] == state]
            if len(sub):
                ax.plot(sub["t_r_s"], sub[col], ".", ms=2.2, alpha=0.5, color=colors[state], label=None)
        _state_spans(ax, states, labels, colors, alpha=0.07)
        _state_mean_segments(ax, clean, states, col, colors, lw=2.0)
        ax.set_ylabel(ylabel)
        ax.legend(handles=_state_legend(labels, colors), loc="upper right", ncol=3)
    axes[1].set_xlabel("Время, с")
    axes[0].set_title("Ударный объём в трёх дыхательных состояниях")
    fig.tight_layout()
    _save(fig, "fig16_sv_states", ctx)


# ---------------------------------------------------------------------------
# 17–18. Средние значения с доверительными интервалами
# ---------------------------------------------------------------------------
def _state_means_bar(
    ctx: dict[str, Any],
    endpoint: str,
    ylabel: str,
    title: str,
    name: str,
    block_col: str | None = None,
) -> None:
    stats_df = ctx["state_stats"]
    blocks = ctx["blocks"]
    labels = ctx["labels"]
    states_present = [s for s in ("normal", "hold_inhale", "hold_exhale") if s in set(stats_df["state"])]
    if not states_present:
        return
    if endpoint == "sv1":
        series = [("sv1", "tab:blue", "SV1, Кубичек"), ("sv2", "tab:green", "SV2, амплитудный")]
    else:
        series = [("hr", "tab:red", "ЧСС")]
    width = 0.34 if len(series) > 1 else 0.55
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.arange(len(states_present))
    indexed = stats_df.set_index("state").reindex(states_present)
    for k, (prefix, color, lab) in enumerate(series):
        mean_col = f"{prefix}_mean"
        lo_col = f"{prefix}_mean_ci95_low"
        hi_col = f"{prefix}_mean_ci95_high"
        if mean_col not in indexed.columns:
            continue
        means = indexed[mean_col].to_numpy(dtype=float)
        lo = indexed[lo_col].to_numpy(dtype=float)
        hi = indexed[hi_col].to_numpy(dtype=float)
        err = np.vstack([np.maximum(means - lo, 0.0), np.maximum(hi - means, 0.0)])
        pos = x + (k - (len(series) - 1) / 2.0) * width
        ax.bar(pos, means, width=width, yerr=err, capsize=4, color=color, alpha=0.75, label=lab)
        # Точки блочных средних только для первого ряда
        if k == 0 and block_col and block_col in blocks.columns:
            rng = np.random.default_rng(1)
            for xi, state in zip(pos, states_present):
                vals = blocks.loc[blocks["state"] == state, block_col].to_numpy()
                vals = vals[np.isfinite(vals)]
                if len(vals):
                    ax.scatter(
                        xi + rng.uniform(-0.09, 0.09, size=len(vals)), vals,
                        s=11, color="0.25", alpha=0.45, zorder=3,
                    )
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(s, s) for s in states_present])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right")
    y0, y1 = ax.get_ylim()
    for xi, state in zip(x, states_present):
        row = stats_df[stats_df["state"] == state].iloc[0]
        ax.text(xi, y0 + 0.02 * (y1 - y0), f"n={int(row['n_quality'])}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    _save(fig, name, ctx)


def fig_state_means_sv(ctx: dict[str, Any]) -> None:
    _state_means_bar(
        ctx, "sv1", "УО, мл", "Средний УО по состояниям (95% ДИ; точки — средние 10-с блоков)",
        "fig17_state_means_sv", block_col="sv1_mean_ml",
    )


def fig_state_means_hr(ctx: dict[str, Any]) -> None:
    _state_means_bar(
        ctx, "hr", "ЧСС, уд/мин", "Средняя ЧСС по состояниям (95% ДИ; точки — средние 10-с блоков)",
        "fig18_state_means_hr", block_col="hr_mean_bpm",
    )


# ---------------------------------------------------------------------------
# 19–20. Boxplot
# ---------------------------------------------------------------------------
def _state_boxplot(
    ctx: dict[str, Any],
    col: str,
    ylabel: str,
    title: str,
    name: str,
) -> None:
    clean = _quality_cycles(ctx)
    labels, colors = ctx["labels"], ctx["colors"]
    states_present = [s for s in ("normal", "hold_inhale", "hold_exhale") if (clean["state"] == s).sum() >= 3]
    if not states_present:
        return
    data = [clean.loc[clean["state"] == s, col].to_numpy() for s in states_present]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    bp = ax.boxplot(
        data, patch_artist=True, widths=0.5, showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5),
        medianprops=dict(color="black", lw=1.2),
        whiskerprops=dict(color="0.3"), capprops=dict(color="0.3"),
        flierprops=dict(marker="o", markersize=2, markerfacecolor="0.6", markeredgecolor="none", alpha=0.5),
    )
    for patch, state in zip(bp["boxes"], states_present):
        patch.set_facecolor(colors[state])
        patch.set_alpha(0.55)
    rng = np.random.default_rng(2)
    for i, (state, vals) in enumerate(zip(states_present, data), start=1):
        xj = i + rng.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(xj, vals, s=7, color=colors[state], alpha=0.30, edgecolors="none", zorder=2)
        ax.text(
            i, ax.get_ylim()[1] - 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            f"n={len(vals)}\nсреднее {np.mean(vals):.1f}\nмедиана {np.median(vals):.1f}",
            ha="center", va="top", fontsize=7.5,
        )
    ax.set_xticks(range(1, len(states_present) + 1))
    ax.set_xticklabels([labels.get(s, s) for s in states_present])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.2, label="медиана"),
            Line2D([0], [0], marker="D", color="white", markeredgecolor="black", markersize=5, label="среднее"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="0.6", markersize=3, label="отдельные циклы"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()
    _save(fig, name, ctx)


def fig_boxplot_sv(ctx: dict[str, Any]) -> None:
    _state_boxplot(
        ctx, "sv1_ml", "УО, мл",
        "Boxplot УО (метод Кубичека) по дыхательным состояниям",
        "fig19_boxplot_sv",
    )


def fig_boxplot_hr(ctx: dict[str, Any]) -> None:
    _state_boxplot(
        ctx, "hr_bpm", "ЧСС, уд/мин",
        "Boxplot ЧСС по дыхательным состояниям",
        "fig20_boxplot_hr",
    )


# ---------------------------------------------------------------------------
# 21. Парные изменения по маневрам
# ---------------------------------------------------------------------------
def fig_maneuver_paired(ctx: dict[str, Any]) -> None:
    m = ctx["maneuvers"]
    if m is None or len(m) == 0:
        return
    labels, colors = ctx["labels"], ctx["colors"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, col, ylabel, title in [
        (axes[0], "delta_sv1_ml", "ΔУО (задержка − локальный фон), мл", "Изменение УО по маневрам"),
        (axes[1], "delta_hr_bpm", "ΔЧСС, уд/мин", "Изменение ЧСС по маневрам"),
    ]:
        if col not in m.columns:
            ax.set_visible(False)
            continue
        positions = []
        vals = []
        colors_list = []
        ticklabels = []
        for state in ("hold_inhale", "hold_exhale"):
            sub = m[m["state"] == state]
            for _, row in sub.iterrows():
                positions.append(len(positions))
                vals.append(float(row[col]))
                colors_list.append(colors[state])
                ticklabels.append(f"{row['start_s']:.0f} с")
        ax.bar(positions, vals, color=colors_list, alpha=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(positions)
        ax.set_xticklabels(ticklabels, rotation=45, ha="right", fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        # Легенда типов
        ax.legend(
            handles=[Patch(facecolor=colors[s], alpha=0.8, label=labels[s]) for s in ("hold_inhale", "hold_exhale")],
            loc="upper right",
        )
    fig.suptitle("Сравнение каждой задержки с локальным фоном до/после (без переходных участков)")
    fig.tight_layout()
    _save(fig, "fig21_maneuver_paired", ctx)


# ---------------------------------------------------------------------------
# 22. Чувствительность к L и rho
# ---------------------------------------------------------------------------
def fig_sensitivity(ctx: dict[str, Any]) -> None:
    sens = ctx["sensitivity"]
    if sens is None or len(sens) == 0:
        return
    cfg = ctx["cfg"]
    default_L = float(cfg["kubicek"]["L_cm"])
    default_rho = float(cfg["kubicek"]["rho_ohm_cm"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for rho, group in sens.groupby("rho_ohm_cm"):
        group = group.sort_values("L_cm")
        axes[0].plot(group["L_cm"], group["sv1_mean_ml"], marker="o", lw=1.3, label=f"ρ={rho:.0f} Ом·см")
        axes[1].plot(
            group["L_cm"], group["sv1_mean_ml"] / (group["L_cm"] ** 2),
            marker="o", lw=1.2, label=f"ρ={rho:.0f} Ом·см",
        )
    axes[0].axvline(default_L, color="k", ls="--", lw=0.9, label=f"L={default_L:.0f} см (принято)")
    axes[0].set_xlabel("L, см")
    axes[0].set_ylabel("Средний SV1, мл")
    axes[0].set_title("Абсолютный УО: SV ∝ ρ·L²")
    axes[0].legend(loc="upper left")
    axes[1].set_xlabel("L, см")
    axes[1].set_ylabel("SV1 / L², мл/см²")
    axes[1].set_title("Нормированный УО (не зависит от L)")
    axes[1].legend(loc="upper right")
    near = sens[
        np.isclose(sens["L_cm"].astype(float), default_L)
        & np.isclose(sens["rho_ohm_cm"].astype(float), default_rho)
    ]
    default_sv = float(near["sv1_mean_ml"].iloc[0]) if len(near) else float("nan")
    _annotate_stats(
        axes[0],
        f"L не измерен.\nПри L={default_L:.0f} см, ρ={default_rho:.0f} Ом·см\n"
        f"средний SV ≈ {default_sv:.1f} мл",
        "lower right",
        7.8,
    )
    fig.tight_layout()
    _save(fig, "fig22_sensitivity", ctx)


# ---------------------------------------------------------------------------
# 23. Контроль качества
# ---------------------------------------------------------------------------
def fig_quality(ctx: dict[str, Any]) -> None:
    summary = ctx["kubicek"].summary
    counts = summary.get("exclusion_counts", {})
    if counts:
        names = {
            "q_rr": "RR вне диапазона",
            "q_ectopic": "эктопия/аномальный RR",
            "q_te": "te вне диапазона",
            "q_dzdt": "dZ/dt вне диапазона",
            "q_z0": "Z0 вне диапазона",
            "q_base": "скачок BASE",
            "q_rheo": "артефакт RHEO",
            "q_sv": "выброс SV",
        }
        labels = [names.get(k, k) for k in counts]
        vals = [int(v) for v in counts.values()]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        axes[0].barh(labels, vals, color="tab:red", alpha=0.75)
        axes[0].set_xlabel("Число циклов с флагом")
        axes[0].set_title(f"Контроль качества: всего циклов {summary['n_cycles']}, качественных {summary['n_quality']}")
        for i, v in enumerate(vals):
            axes[0].text(v + 0.2, i, str(v), va="center", fontsize=8)
        axes[0].invert_yaxis()

        stats_df = ctx["state_stats"]
        states_present = [s for s in ("normal", "hold_inhale", "hold_exhale") if s in set(stats_df["state"])]
        if states_present:
            frac = stats_df.set_index("state").reindex(states_present)["fraction_quality"].to_numpy() * 100
            bars = axes[1].bar(
                range(len(states_present)), frac,
                color=[ctx["colors"][s] for s in states_present], alpha=0.75,
            )
            axes[1].set_xticks(range(len(states_present)))
            axes[1].set_xticklabels([ctx["labels"].get(s, s) for s in states_present])
            axes[1].set_ylabel("Доля качественных циклов, %")
            axes[1].set_ylim(0, 105)
            axes[1].set_title("Качество циклов по состояниям")
            for bar, v in zip(bars, frac):
                axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
        fig.tight_layout()
        _save(fig, "fig23_quality", ctx)


# ---------------------------------------------------------------------------
# 24. Спектры
# ---------------------------------------------------------------------------
def fig_spectra(ctx: dict[str, Any]) -> None:
    f = ctx["filtered"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for x, label, color in [
        (f.rheo_raw_mohm, "RHEO_1 (ΔZ)", "tab:blue"),
        (f.base_raw_ohm, "BASE_1 (Z0)", "tab:orange"),
        (f.ecg_raw_v, "ECG", "tab:green"),
    ]:
        freq, pxx = spectrum(x, f.fs_hz, 60.0)
        pxx = pxx / np.nanmax(pxx)
        ax.semilogy(freq, pxx, lw=0.8, label=label, color=color)
    ax.axvline(0.30, color="0.4", ls=":", lw=0.9)
    ax.axvline(1.00, color="0.4", ls=":", lw=0.9)
    ax.text(0.31, 0.6, "дыхание ~0.3 Гц", fontsize=7.5, rotation=90, va="center")
    ax.text(1.02, 0.6, "кардио ~1 Гц", fontsize=7.5, rotation=90, va="center")
    ax.set_xlim(0, 5)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Нормированная PSD")
    ax.set_title("Спектры исходных сигналов (Welch, окно 60 с)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig24_spectra", ctx)


# ---------------------------------------------------------------------------
# 25. АЧХ фильтров
# ---------------------------------------------------------------------------
def fig_filter_response(ctx: dict[str, Any]) -> None:
    f = ctx["filtered"]
    cfg = ctx["cfg"]
    fs = f.fs_hz
    filters = []
    fc = cfg["filters"]
    filters.append(("ЭКГ 0.5–40 Гц", butter_sos(fs, tuple(map(float, fc["ecg"]["morphology_band_hz"])), "bandpass", int(fc["ecg"]["order"])), "tab:green"))
    filters.append(("ЭКГ детекция 8–30 Гц", butter_sos(fs, tuple(map(float, fc["ecg"]["detection_band_hz"])), "bandpass", int(fc["ecg"]["order"])), "tab:olive"))
    filters.append(("RHEO ФВЧ 0.55 Гц", butter_sos(fs, float(fc["rheo"]["highpass_hz"]), "highpass", int(fc["rheo"]["order"])), "tab:blue"))
    filters.append(("RHEO ФНЧ 20 Гц", butter_sos(fs, float(fc["rheo"]["lowpass_hz"]), "lowpass", int(fc["rheo"]["order"])), "tab:cyan"))
    filters.append(("Дыхание 0.08–0.6 Гц", butter_sos(fs, tuple(map(float, fc["respiration"]["band_hz"])), "bandpass", int(fc["respiration"]["order"])), "tab:purple"))
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, sos, color in filters:
        w, h = filter_frequency_response(sos, fs, 4096)
        ax.semilogy(w, np.maximum(h, 1e-6), lw=1.1, label=label, color=color)
    ax.set_xlim(0, 50)
    ax.set_ylim(1e-4, 2)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплитудный коэффициент передачи")
    ax.set_title("АЧХ применяемых Butterworth-фильтров (sosfiltfilt, нулевая фаза)")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    _save(fig, "fig25_filter_response", ctx)


# ---------------------------------------------------------------------------
# 26. Обоснование типа реографического сигнала
# ---------------------------------------------------------------------------
def fig_signal_type(ctx: dict[str, Any]) -> None:
    f = ctx["filtered"]
    kb = ctx["kubicek"]
    t = ctx["data"].time_s
    z = _zoom_slice(t, 610.0, 12.0)
    low = f.rheo_raw_mohm - f.rheo_filtered_mohm
    fig, axes = plt.subplots(5, 1, figsize=(15, 11), sharex=True)
    axes[0].plot(t[z], f.rheo_raw_mohm[z], lw=1.0, color="tab:blue", label="RHEO_1")
    axes[0].set_ylabel("RHEO_1, мОм")
    axes[0].set_title("RHEO_1 — это ΔZ (мОм), а не dZ/dt: видны дыхательный дрейф и пульсовая составляющая")
    axes[1].plot(t[z], low[z], lw=1.0, color="tab:purple", label="медленная часть")
    axes[1].set_ylabel("медленная часть, мОм")
    axes[2].plot(t[z], f.rheo_filtered_mohm[z], lw=1.0, color="tab:cyan", label="ΔZ 0.55–20 Гц")
    axes[2].set_ylabel("ΔZ 0.55–20 Гц, мОм")
    if kb.drdt_ohm_s is not None:
        axes[3].plot(t[z], kb.drdt_ohm_s[z] * 1000.0, lw=1.0, color="tab:brown", label="dZ/dt")
    axes[3].set_ylabel("dZ/dt, мОм/с")
    axes[4].plot(t[z], _ecg_mv(f.ecg_filtered_v[z]), lw=0.9, color="tab:green", label="ЭКГ")
    axes[4].set_ylabel("ECG, мВ")
    axes[4].set_xlabel("Время, с")
    for ax in axes[1:]:
        ax.legend(loc="upper right", fontsize=6.5)
    for ax in axes:
        for p in ctx["peaks"].indices[(ctx["peaks"].times_s >= t[z][0]) & (ctx["peaks"].times_s <= t[z][-1])]:
            ax.axvline(t[p], color="k", ls=":", lw=0.4)
    _annotate_stats(
        axes[0],
        "RHEO_1 — это ΔZ (мОм), не dZ/dt:\n"
        "есть большой медленный компонент и ненулевое среднее.\n"
        "Производная dZ/dt вычислена из ΔZ с учётом fs.",
        "upper left", 6.8,
    )
    fig.tight_layout()
    _save(fig, "fig26_signal_type", ctx)


# ---------------------------------------------------------------------------
# 27. Случайные окна проверки R-детекции
# ---------------------------------------------------------------------------
def fig_ecg_detection_qa(ctx: dict[str, Any]) -> None:
    f = ctx["filtered"]
    peaks = ctx["peaks"]
    t = ctx["data"].time_s
    rng = np.random.default_rng(int(ctx["cfg"].get("random_seed", 0)))
    starts = rng.uniform(30.0, max(31.0, t[-1] - 30.0), size=6)
    fig, axes = plt.subplots(3, 2, figsize=(16, 10), sharex=False)
    for ax, a in zip(axes.ravel(), starts):
        z = _zoom_slice(t, a + 7.5, 15.0)
        ax.plot(t[z], _ecg_mv(f.ecg_raw_v[z]), lw=0.8, color="tab:green", label="ЭКГ")
        m = (peaks.times_s >= t[z][0]) & (peaks.times_s <= t[z][-1])
        ax.plot(peaks.times_s[m], _ecg_mv(f.ecg_raw_v[peaks.indices[m]]), "v", ms=4.5, color="tab:red", label="R-зубцы")
        ax.set_title(f"{t[z][0]:.0f}–{t[z][-1]:.0f} с: {int(m.sum())} R-зубцов", fontsize=9)
        ax.set_ylabel("ECG, мВ")
        ax.set_xlabel("Время, с")
        ax.legend(loc="upper right", fontsize=7)
    fig.suptitle("Случайные 15-секундные окна: визуальная проверка подавления ложных и пропущенных R-зубцов")
    fig.tight_layout()
    _save(fig, "fig27_ecg_detection_qa", ctx)


# ---------------------------------------------------------------------------
# Каталог и запуск
# ---------------------------------------------------------------------------
FIGURE_CATALOG: list[tuple[str, str, Callable[[dict[str, Any]], None]]] = [
    ("fig00_overview", "Обзор исходных сигналов", fig_overview),
    ("fig01_raw_rheo", "Исходная реограмма", fig_raw_filtered_channels),
    ("fig07_ecg_r_peaks", "ЭКГ с R-зубцами", fig_ecg_r_peaks),
    ("fig08_hr_timeseries", "ЧСС во времени", fig_hr_timeseries),
    ("fig09_cycle_examples", "Примеры кардиоциклов", fig_cycle_examples),
    ("fig10_cycle_overlay", "Наложение кардиоциклов", fig_cycle_overlay),
    ("fig11_sv_timeseries", "УО во времени", fig_sv_timeseries),
    ("fig12_method_comparison", "Сравнение методов", fig_method_comparison),
    ("fig13_sv_distribution", "Распределение УО", fig_sv_distribution),
    ("fig14_respiration_states", "Дыхательные состояния", fig_respiration_states),
    ("fig14b_respiration_zoom", "Увеличенные фрагменты задержек", fig_respiration_zoom),
    ("fig15_hr_states", "ЧСС по состояниям", fig_hr_states),
    ("fig16_sv_states", "УО по состояниям", fig_sv_states),
    ("fig17_state_means_sv", "Средние УО", fig_state_means_sv),
    ("fig18_state_means_hr", "Средние ЧСС", fig_state_means_hr),
    ("fig19_boxplot_sv", "Boxplot УО", fig_boxplot_sv),
    ("fig20_boxplot_hr", "Boxplot ЧСС", fig_boxplot_hr),
    ("fig21_maneuver_paired", "Парные изменения по маневрам", fig_maneuver_paired),
    ("fig22_sensitivity", "Чувствительность к L и rho", fig_sensitivity),
    ("fig23_quality", "Контроль качества", fig_quality),
    ("fig24_spectra", "Спектры", fig_spectra),
    ("fig25_filter_response", "АЧХ фильтров", fig_filter_response),
    ("fig26_signal_type", "Тип реографического сигнала", fig_signal_type),
    ("fig27_ecg_detection_qa", "Проверка R-детекции", fig_ecg_detection_qa),
]


def generate_all_figures(ctx: dict[str, Any]) -> list[str]:
    """Строит все графики; ошибки одного графика не останавливают остальные."""
    setup_style(ctx["cfg"])
    failures: list[str] = []
    # fig_raw_filtered_channels создаёт сразу шесть файлов
    for name, description, func in FIGURE_CATALOG:
        try:
            func(ctx)
        except Exception as exc:
            LOGGER.exception("Не удалось построить %s (%s): %s", name, description, exc)
            failures.append(name)
    # Индекс рисунков
    out = Path(ctx["cfg"]["_figures_path"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, description, _ in FIGURE_CATALOG:
        if name == "fig01_raw_rheo":
            for n, d in [
                ("fig01_raw_rheo", "Исходная RHEO_1"),
                ("fig02_filtered_rheo", "Отфильтрованная RHEO_1"),
                ("fig03_raw_base", "Исходный BASE_1"),
                ("fig04_filtered_base", "Отфильтрованный BASE_1"),
                ("fig05_raw_ecg", "Исходная ЭКГ"),
                ("fig06_filtered_ecg", "Отфильтрованная ЭКГ"),
            ]:
                rows.append({"file": f"{n}.png", "description": d, "exists": (out / f"{n}.png").exists()})
        else:
            rows.append({"file": f"{name}.png", "description": description, "exists": (out / f"{name}.png").exists()})
    pd.DataFrame(rows).to_csv(out / "figures_index.csv", index=False, encoding="utf-8-sig")
    if failures:
        LOGGER.warning("Не построены рисунки: %s", ", ".join(failures))
    return failures


