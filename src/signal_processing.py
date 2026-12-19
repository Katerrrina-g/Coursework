"""Цифровая фильтрация сигналов и выделение дыхательной составляющей."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt, sosfreqz, welch

from .data_loader import SignalData

LOGGER = logging.getLogger(__name__)


@dataclass
class FilteredSignals:
    """Отфильтрованные сигналы и вспомогательные ряды."""

    fs_hz: float
    time_s: np.ndarray
    ecg_raw_v: np.ndarray
    ecg_filtered_v: np.ndarray
    ecg_detection_v: np.ndarray
    rheo_raw_mohm: np.ndarray
    rheo_filtered_mohm: np.ndarray
    rheo_resp_mohm: np.ndarray
    base_raw_ohm: np.ndarray
    base_filtered_ohm: np.ndarray
    resp_amp_time_s: np.ndarray
    resp_amp_mohm: np.ndarray
    resp_amp_base_ohm: np.ndarray
    config: dict[str, Any]

    @property
    def n_samples(self) -> int:
        return int(len(self.ecg_raw_v))

    @property
    def duration_s(self) -> float:
        return float((self.n_samples - 1) / self.fs_hz)


def _validate_cutoff(fs: float, low: float, high: float) -> None:
    nyq = fs / 2.0
    if not (0 < low < high < nyq):
        raise ValueError(f"Некорректные частоты фильтра: low={low}, high={high}, Nyquist={nyq}")


def butter_sos(
    fs: float,
    cutoff: float | tuple[float, float],
    btype: str,
    order: int,
) -> np.ndarray:
    """Возвращает SOS-коэффициенты Butterworth с проверкой частот."""
    if btype == "bandpass":
        low, high = (float(cutoff[0]), float(cutoff[1]))  # type: ignore[index]
        _validate_cutoff(fs, low, high)
        wn = [low, high]
    elif btype in {"lowpass", "highpass"}:
        fc = float(cutoff)  # type: ignore[arg-type]
        if not (0 < fc < fs / 2):
            raise ValueError(f"Частота среза {fc} Гц вне диапазона (0, {fs/2})")
        wn = fc
    else:
        raise ValueError(f"Неизвестный тип фильтра: {btype}")
    return butter(order, wn, btype=btype, fs=fs, output="sos")


def zero_phase_filter(x: np.ndarray, sos: np.ndarray, name: str = "signal") -> np.ndarray:
    """Нулевая фаза (filtfilt) с проверкой результата."""
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name}: фильтрация невозможна, есть неконечные значения")
    y = sosfiltfilt(sos, x)
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{name}: после фильтрации появились неконечные значения")
    return y


def _respiration_amplitude(
    resp: np.ndarray,
    fs: float,
    window_s: float,
    grid_step_s: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Скользящее СКО дыхательного сигнала на равномерной сетке."""
    n = max(3, int(round(window_s * fs)))
    step = max(1, int(round(grid_step_s * fs)))
    # Быстрый расчёт скользящего среднего и среднего квадрата
    mean = uniform_filter1d(resp, size=n, mode="nearest")
    mean_sq = uniform_filter1d(resp * resp, size=n, mode="nearest")
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(var)
    idx = np.arange(n // 2, len(resp) - n // 2 + 1, step)
    t = idx / fs
    return t, std[idx]


def filter_signals(data: SignalData, cfg: dict[str, Any]) -> FilteredSignals:
    """Фильтрует ЭКГ, реограмму и базовое сопротивление.

    - ЭКГ: полосовой фильтр 0.5–40 Гц для морфологии и 8–30 Гц для детекции.
    - RHEO: ФВЧ 0.55 Гц (удаление дыхания) + ФНЧ 20 Гц (шум).
    - BASE: ФНЧ 2 Гц; Z0 затем считается медианой на каждом цикле.
    - Дыхание: полосовой фильтр 0.08–0.6 Гц из исходной RHEO.
    """
    fs = float(data.fs_hz)
    f = cfg["filters"]
    order = int(f["ecg"]["order"])

    ecg_lo, ecg_hi = map(float, f["ecg"]["morphology_band_hz"])
    ecg_sos = butter_sos(fs, (ecg_lo, ecg_hi), "bandpass", order)
    ecg_filtered = zero_phase_filter(data.ecg_v, ecg_sos, "ECG morphology")

    det_lo, det_hi = map(float, f["ecg"]["detection_band_hz"])
    det_sos = butter_sos(fs, (det_lo, det_hi), "bandpass", order)
    ecg_detection = zero_phase_filter(data.ecg_v, det_sos, "ECG detection")

    rheo_order = int(f["rheo"]["order"])
    rheo_hp = butter_sos(fs, float(f["rheo"]["highpass_hz"]), "highpass", rheo_order)
    rheo_filtered = zero_phase_filter(data.rheo_mohm, rheo_hp, "RHEO highpass")
    rheo_lp = butter_sos(fs, float(f["rheo"]["lowpass_hz"]), "lowpass", rheo_order)
    rheo_filtered = zero_phase_filter(rheo_filtered, rheo_lp, "RHEO lowpass")

    base_order = int(f["base"]["order"])
    base_sos = butter_sos(fs, float(f["base"]["lowpass_hz"]), "lowpass", base_order)
    base_filtered = zero_phase_filter(data.base_ohm, base_sos, "BASE lowpass")

    resp_lo, resp_hi = map(float, f["respiration"]["band_hz"])
    resp_sos = butter_sos(fs, (resp_lo, resp_hi), "bandpass", int(f["respiration"]["order"]))
    rheo_resp = zero_phase_filter(data.rheo_mohm, resp_sos, "RHEO respiration")

    amp_t, amp_rheo = _respiration_amplitude(
        rheo_resp, fs, float(f["respiration"]["amplitude_window_s"])
    )
    # Амплитуда дыхания по BASE_1 в тех же окнах (удобно для контроля)
    resp_base = zero_phase_filter(data.base_ohm, resp_sos, "BASE respiration")
    _, amp_base = _respiration_amplitude(
        resp_base, fs, float(f["respiration"]["amplitude_window_s"])
    )
    # Сетки могут отличаться на один отсчёт; приводим к общей длине
    n = min(len(amp_t), len(amp_rheo), len(amp_base))
    amp_t, amp_rheo, amp_base = amp_t[:n], amp_rheo[:n], amp_base[:n]

    LOGGER.info(
        "Фильтрация завершена: %d отсчётов, fs=%.3f Гц, длительность %.1f с",
        len(ecg_filtered), fs, (len(ecg_filtered) - 1) / fs,
    )
    return FilteredSignals(
        fs_hz=fs,
        time_s=data.time_s,
        ecg_raw_v=data.ecg_v,
        ecg_filtered_v=ecg_filtered,
        ecg_detection_v=ecg_detection,
        rheo_raw_mohm=data.rheo_mohm,
        rheo_filtered_mohm=rheo_filtered,
        rheo_resp_mohm=rheo_resp,
        base_raw_ohm=data.base_ohm,
        base_filtered_ohm=base_filtered,
        resp_amp_time_s=amp_t,
        resp_amp_mohm=amp_rheo,
        resp_amp_base_ohm=amp_base,
        config=cfg,
    )


def detect_breath_hold_candidates(
    resp_amp_time_s: np.ndarray,
    resp_amp_mohm: np.ndarray,
    threshold_mohm: float = 15.0,
    min_duration_s: float = 6.0,
    merge_gap_s: float = 2.0,
) -> list[dict[str, float]]:
    """Ищет участки низкой амплитуды дыхания (кандидаты на задержку).

    Это только предварительный поиск. Итоговые границы состояний задаются
    в конфигурации вручную после визуальной проверки.
    """
    t = np.asarray(resp_amp_time_s)
    amp = np.asarray(resp_amp_mohm)
    if len(t) != len(amp) or len(t) < 3:
        return []
    flat = amp < float(threshold_mohm)
    segments: list[list[float]] = []
    i = 0
    while i < len(flat):
        if flat[i]:
            j = i
            while j < len(flat) and flat[j]:
                j += 1
            segments.append([float(t[i]), float(t[j - 1])])
            i = j
        else:
            i += 1
    # Объединение близких сегментов
    merged: list[list[float]] = []
    for seg in segments:
        if merged and seg[0] - merged[-1][1] <= merge_gap_s:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)
    result = []
    for a, b in merged:
        if b - a >= min_duration_s:
            m = (t >= a) & (t <= b)
            result.append(
                {
                    "start_s": round(a, 3),
                    "end_s": round(b, 3),
                    "duration_s": round(b - a, 3),
                    "mean_amplitude_mohm": float(np.mean(amp[m])),
                    "max_amplitude_mohm": float(np.max(amp[m])),
                }
            )
    return result


def spectrum(
    x: np.ndarray, fs: float, nperseg_s: float = 60.0
) -> tuple[np.ndarray, np.ndarray]:
    """Оценка спектральной плотности мощности (Welch)."""
    nperseg = min(len(x), max(16, int(nperseg_s * fs)))
    x = np.asarray(x, dtype=float)
    x = x - np.nanmean(x)
    f, pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    return f, pxx


def filter_frequency_response(
    sos: np.ndarray, fs: float, n: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """АЧХ/ФЧХ для графика проверки фильтра."""
    w, h = sosfreqz(sos, worN=n, fs=fs)
    return w, np.abs(h)


def save_filtered_signals(filtered: FilteredSignals, path: str | Path) -> Path:
    """Сохраняет отфильтрованные сигналы в сжатый NPZ (float32)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        fs_hz=np.float64(filtered.fs_hz),
        time_s=filtered.time_s.astype(np.float64),
        ecg_raw_v=filtered.ecg_raw_v.astype(np.float32),
        ecg_filtered_v=filtered.ecg_filtered_v.astype(np.float32),
        ecg_detection_v=filtered.ecg_detection_v.astype(np.float32),
        rheo_raw_mohm=filtered.rheo_raw_mohm.astype(np.float32),
        rheo_filtered_mohm=filtered.rheo_filtered_mohm.astype(np.float32),
        rheo_resp_mohm=filtered.rheo_resp_mohm.astype(np.float32),
        base_raw_ohm=filtered.base_raw_ohm.astype(np.float32),
        base_filtered_ohm=filtered.base_filtered_ohm.astype(np.float32),
        resp_amp_time_s=filtered.resp_amp_time_s.astype(np.float32),
        resp_amp_mohm=filtered.resp_amp_mohm.astype(np.float32),
        resp_amp_base_ohm=filtered.resp_amp_base_ohm.astype(np.float32),
    )
    LOGGER.info("Отфильтрованные сигналы сохранены: %s", path)
    return path
