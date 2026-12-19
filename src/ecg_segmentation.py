"""Обнаружение R-зубцов ЭКГ и сегментация сердечных циклов.

Алгоритм близок к Pan–Tompkins: полосовая фильтрация, производная,
квадрат, скользящее среднее и адаптивный порог. Дополнительно используется
корреляция с медианным шаблоном R-зубца для подавления артефактов и
поиск пропущенных ударов в длинных RR-интервалах.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

LOGGER = logging.getLogger(__name__)


@dataclass
class ECGPeaks:
    indices: np.ndarray
    times_s: np.ndarray
    amplitudes_v: np.ndarray
    correlations: np.ndarray
    rr_prev_s: np.ndarray
    rr_next_s: np.ndarray
    hr_prev_bpm: np.ndarray
    hr_next_bpm: np.ndarray
    rr_ratio: np.ndarray
    ectopic: np.ndarray
    template: np.ndarray
    template_time_s: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.indices))

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "peak_id": np.arange(len(self)),
                "sample_index": self.indices,
                "time_s": self.times_s,
                "amplitude_v": self.amplitudes_v,
                "template_corr": self.correlations,
                "rr_prev_s": self.rr_prev_s,
                "rr_next_s": self.rr_next_s,
                "hr_prev_bpm": self.hr_prev_bpm,
                "hr_next_bpm": self.hr_next_bpm,
                "rr_ratio": self.rr_ratio,
                "ectopic": self.ectopic,
            }
        )


def _refine_peaks(bp: np.ndarray, candidates: np.ndarray, fs: float, halfwidth_s: float = 0.06) -> np.ndarray:
    """Уточняет положение пика по максимуму |bp| в окне ±halfwidth."""
    w = max(1, int(round(halfwidth_s * fs)))
    refined = np.empty(len(candidates), dtype=int)
    for k, p in enumerate(candidates):
        a = max(0, int(p) - w)
        b = min(len(bp), int(p) + w + 1)
        refined[k] = a + int(np.argmax(np.abs(bp[a:b])))
    return refined


def _normalise_windows(windows: np.ndarray) -> np.ndarray:
    x = windows.astype(float, copy=True)
    x -= x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return x / norms


def _template_correlations(
    bp: np.ndarray, peaks: np.ndarray, halfwidth: int, template: np.ndarray
) -> np.ndarray:
    result = np.full(len(peaks), np.nan, dtype=float)
    for i, p in enumerate(peaks):
        a, b = int(p) - halfwidth, int(p) + halfwidth
        if a < 0 or b > len(bp):
            continue
        x = bp[a:b].astype(float, copy=True)
        x -= x.mean()
        norm = np.linalg.norm(x)
        if norm < 1e-12:
            continue
        result[i] = float((x / norm) @ template)
    return result


def _enforce_refractory(
    peaks: np.ndarray, scores: np.ndarray, fs: float, refractory_s: float
) -> tuple[np.ndarray, int]:
    """Удаляет повторные пики ближе refractory, оставляя лучший по score."""
    if len(peaks) == 0:
        return peaks, 0
    order = np.argsort(peaks)
    peaks = peaks[order]
    scores = scores[order]
    keep_pos: list[int] = []
    removed = 0
    min_dist = int(round(refractory_s * fs))
    for pos, (p, score) in enumerate(zip(peaks, scores)):
        if not keep_pos:
            keep_pos.append(pos)
            continue
        if p - peaks[keep_pos[-1]] >= min_dist:
            keep_pos.append(pos)
        else:
            removed += 1
            # Заменяем предыдущий, если текущий лучше по корреляции
            prev = keep_pos[-1]
            if np.isfinite(score) and (not np.isfinite(scores[prev]) or score > scores[prev]):
                keep_pos[-1] = pos
    return peaks[np.asarray(keep_pos, dtype=int)], removed


def detect_r_peaks(
    ecg_detection_v: np.ndarray,
    fs: float,
    cfg: dict[str, Any],
) -> ECGPeaks:
    """Детектирует R-зубцы и возвращает таблицу параметров."""
    c = cfg["ecg"]
    x = np.asarray(ecg_detection_v, dtype=float)
    n = len(x)
    if n < int(2 * fs):
        raise ValueError("Слишком короткая запись для детекции R-зубцов")

    # 1. Производная, квадрат, интеграл
    d = np.diff(x, prepend=x[0])
    win = max(3, int(round(0.12 * fs)))
    integ = uniform_filter1d(d * d, size=win, mode="nearest")

    # 2. Клиппирование выбросов и адаптивный порог
    clip_pct = float(c.get("clip_percentile", 99.5))
    cap = float(np.percentile(integ, clip_pct))
    if not np.isfinite(cap) or cap <= 0:
        cap = float(np.max(integ))
    integ_clipped = np.minimum(integ, cap)
    local_max = maximum_filter1d(integ_clipped, size=max(3, int(round(float(c["detection_window_s"]) * fs))), mode="nearest")
    threshold = float(c["threshold_fraction"]) * local_max + float(
        c.get("threshold_floor_fraction", 0.02)
    ) * float(np.median(integ_clipped))

    candidates, _ = find_peaks(
        integ_clipped,
        height=threshold,
        distance=max(1, int(round(float(c["min_peak_distance_s"]) * fs))),
    )
    if len(candidates) == 0:
        raise RuntimeError("R-зубцы не найдены: проверьте качество ЭКГ и параметры детектора")

    refined = _refine_peaks(x, candidates, fs)
    refined = np.unique(refined)

    # 3. Шаблон R-зубца и корреляция
    halfwidth = max(3, int(round(float(c["template_halfwidth_s"]) * fs)))
    valid = refined[(refined >= halfwidth) & (refined < n - halfwidth)]
    windows = np.stack([x[p - halfwidth : p + halfwidth] for p in valid])
    windows_n = _normalise_windows(windows)
    template = np.median(windows_n, axis=0)
    norm = np.linalg.norm(template)
    template = template / norm if norm > 1e-12 else template
    corr = _template_correlations(x, refined, halfwidth, template)
    corr_min = float(c["template_corr_min"])
    good = np.isfinite(corr) & (corr >= corr_min)
    removed_low_corr = int((~good).sum())
    peaks = refined[good]
    scores = corr[good]

    # 4. Подавление повторных срабатываний
    peaks, removed_refractory = _enforce_refractory(
        peaks, scores, fs, float(c["refractory_s"])
    )
    scores = _template_correlations(x, peaks, halfwidth, template)

    # 5. Поиск пропущенных ударов в аномально длинных RR
    inserted = 0
    if len(peaks) > 2:
        rr = np.diff(peaks)
        median_rr = float(np.median(rr))
        factor = float(c.get("searchback_rr_factor", 1.6))
        if median_rr > 0:
            new_peaks: list[tuple[int, float]] = []
            for i in range(len(peaks) - 1):
                if rr[i] <= factor * median_rr:
                    continue
                a = int(peaks[i] + 0.30 * fs)
                b = int(peaks[i + 1] - 0.30 * fs)
                if b - a < int(0.20 * fs):
                    continue
                seg = integ_clipped[a:b]
                local = maximum_filter1d(seg, size=max(3, int(1.5 * fs)), mode="nearest")
                thr = float(c.get("searchback_height_fraction", 0.05)) * local + 0.02 * float(
                    np.median(seg)
                )
                cand, _ = find_peaks(seg, height=thr, distance=max(1, int(0.25 * fs)))
                best: tuple[int, float] | None = None
                for q in cand:
                    pp = int(a + q)
                    cq = _template_correlations(x, np.array([pp]), halfwidth, template)[0]
                    if np.isfinite(cq) and cq >= float(c.get("searchback_corr_min", 0.55)):
                        if best is None or cq > best[1]:
                            best = (pp, cq)
                if best is not None:
                    new_peaks.append(best)
            if new_peaks:
                n_before = len(peaks)
                all_peaks = np.concatenate([peaks, np.array([p for p, _ in new_peaks])])
                all_scores = np.concatenate([scores, np.array([s for _, s in new_peaks])])
                order = np.argsort(all_peaks)
                all_peaks, all_scores = all_peaks[order], all_scores[order]
                peaks, _ = _enforce_refractory(
                    all_peaks, all_scores, fs, float(c["refractory_s"])
                )
                scores = _template_correlations(x, peaks, halfwidth, template)
                inserted = int(len(peaks) - n_before)

    if len(peaks) < 3:
        raise RuntimeError("Найдено слишком мало R-зубцов для анализа")

    # 6. RR, ЧСС, локальная оценка эктопичности
    times = peaks / fs
    rr_prev = np.full(len(peaks), np.nan)
    rr_next = np.full(len(peaks), np.nan)
    rr_prev[1:] = np.diff(times)
    rr_next[:-1] = np.diff(times)
    hr_prev = 60.0 / rr_prev
    hr_next = 60.0 / rr_next
    rr_ratio = np.ones(len(peaks), dtype=float)
    for i in range(len(peaks)):
        a = max(0, i - 5)
        b = min(len(peaks) - 1, i + 6)
        local = np.concatenate([rr_prev[a:b], rr_next[a:b]])
        local = local[np.isfinite(local)]
        if len(local) >= 3:
            med = float(np.median(local))
            if med > 0 and np.isfinite(rr_prev[i]):
                rr_ratio[i] = rr_prev[i] / med
    ectopic = (rr_ratio < float(c.get("ectopic_rr_low", 0.75))) | (
        rr_ratio > float(c.get("ectopic_rr_high", 1.30))
    )
    # Первый/последний пик не могут быть полноценно проверены
    ectopic[0] = False
    ectopic[-1] = False

    diagnostics = {
        "n_candidates": int(len(candidates)),
        "n_after_refine": int(len(refined)),
        "removed_low_correlation": removed_low_corr,
        "removed_refractory": removed_refractory,
        "inserted_searchback": inserted,
        "n_peaks": int(len(peaks)),
        "median_rr_s": float(np.nanmedian(rr_next)),
        "median_hr_bpm": float(60.0 / np.nanmedian(rr_next)),
        "min_rr_s": float(np.nanmin(rr_next)),
        "max_rr_s": float(np.nanmax(rr_next)),
        "median_template_corr": float(np.nanmedian(scores)),
        "min_template_corr": float(np.nanmin(scores)),
        "n_ectopic": int(ectopic.sum()),
        "clip_cap": cap,
        "threshold_median": float(np.median(threshold)),
    }
    LOGGER.info(
        "R-зубцы: %d (кандидатов %d, удалено по корреляции %d, по рефрактерности %d, добавлено %d)",
        len(peaks), len(candidates), removed_low_corr, removed_refractory, inserted,
    )
    LOGGER.info(
        "ЧСС: медиана %.1f уд/мин, RR %.3f–%.3f с, эктопических/аномальных %d",
        diagnostics["median_hr_bpm"], diagnostics["min_rr_s"], diagnostics["max_rr_s"],
        diagnostics["n_ectopic"],
    )
    return ECGPeaks(
        indices=peaks.astype(int),
        times_s=times,
        amplitudes_v=np.asarray(x[peaks], dtype=float),
        correlations=np.asarray(scores, dtype=float),
        rr_prev_s=rr_prev,
        rr_next_s=rr_next,
        hr_prev_bpm=hr_prev,
        hr_next_bpm=hr_next,
        rr_ratio=rr_ratio,
        ectopic=ectopic,
        template=np.asarray(template, dtype=float),
        template_time_s=np.arange(-halfwidth, halfwidth) / fs,
        diagnostics=diagnostics,
    )


def cycle_windows(
    signals: dict[str, np.ndarray],
    peaks: ECGPeaks,
    fs: float,
    pre_s: float = 0.25,
    post_s: float = 0.75,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Вырезает фиксированные окна вокруг R-зубцов для визуализации.

    Возвращает относительное время и словарь массивов формы (n_cycles, n_samples).
    Для гемодинамических расчётов используется отдельная разметка R–R.
    """
    pre = int(round(pre_s * fs))
    post = int(round(post_s * fs))
    n = len(signals[next(iter(signals))])
    valid = peaks.indices[(peaks.indices >= pre) & (peaks.indices + post <= n)]
    t_rel = np.arange(-pre, post) / fs
    out = {name: np.stack([x[p - pre : p + post] for p in valid]) for name, x in signals.items()}
    return t_rel, out


def extract_cycle_fragments(
    signals: dict[str, np.ndarray],
    peak_indices: np.ndarray,
    fs: float,
    pre_s: float = 0.20,
    post_s: float = 0.60,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Вырезает одинаковые окна вокруг R для сохранения фрагментов циклов.

    Возвращает относительное время, индексы валидных пиков и словарь массивов
    формы (n_cycles, n_samples).
    """
    pre = int(round(pre_s * fs))
    post = int(round(post_s * fs))
    if not signals:
        raise ValueError("Нет сигналов для нарезки циклов")
    n = len(next(iter(signals.values())))
    valid = np.asarray(peak_indices, dtype=int)
    valid = valid[(valid >= pre) & (valid + post <= n)]
    t_rel = np.arange(-pre, post) / fs
    if len(valid) == 0:
        return t_rel, valid, {
            name: np.empty((0, len(t_rel)), dtype=float) for name in signals
        }
    fragments = {
        name: np.stack([np.asarray(x, dtype=float)[p - pre : p + post] for p in valid])
        for name, x in signals.items()
    }
    return t_rel, valid, fragments


def save_peaks(peaks: ECGPeaks, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "r_peaks.csv"
    peaks.to_dataframe().to_csv(path, index=False, encoding="utf-8-sig")
    return path
