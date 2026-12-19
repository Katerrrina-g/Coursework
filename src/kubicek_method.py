"""Расчёт ударного объёма классическим методом Кубичека.

Формула:
    SV = rho * L^2 / Z0^2 * |dZ/dt|_max * te

Единицы: rho — Ом·см, L — см, Z0 — Ом, dZ/dt — Ом/с, te — с,
результат — см^3 (мл).

Важно: RHEO_1 в исходной записи является изменением импеданса ΔZ (мОм),
а не производной dZ/dt. Производная вычисляется по отфильтрованному ΔZ.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .ecg_segmentation import ECGPeaks

LOGGER = logging.getLogger(__name__)


@dataclass
class KubicekResult:
    cycles: pd.DataFrame
    ensemble: dict[str, np.ndarray]
    summary: dict[str, Any] = field(default_factory=dict)
    dz_ohm: np.ndarray | None = None
    drdt_ohm_s: np.ndarray | None = None


def _odd_window(seconds: float, fs: float, minimum: int = 5) -> int:
    n = int(round(seconds * fs))
    if n % 2 == 0:
        n += 1
    return max(minimum, n)


def _local_rr_ratio(rr: np.ndarray, i: int, half: int = 5) -> float:
    a, b = max(0, i - half), min(len(rr), i + half + 1)
    local = rr[a:b]
    local = local[np.isfinite(local) & (local > 0)]
    if len(local) < 3 or not np.isfinite(rr[i]) or rr[i] <= 0:
        return np.nan
    med = float(np.median(local))
    return float(rr[i] / med) if med > 0 else np.nan


def _to_ohm_scale(unit: str) -> float:
    unit = str(unit).lower().replace("μ", "u").replace("µ", "u")
    if "ohm" in unit and "mohm" in unit:
        return 1e-3
    if unit in {"mohm", "mω", "mohm/s", "mω/s"}:
        return 1e-3
    if "mohm" in unit or "mω" in unit:
        return 1e-3
    return 1.0


def kubicek_sv(
    rho_ohm_cm: float,
    L_cm: float,
    z0_ohm: float,
    dzdt_max_ohm_s: float,
    te_s: float,
) -> float:
    """Классическая формула Кубичека с проверкой размерностей."""
    if not np.isfinite(z0_ohm) or z0_ohm <= 0:
        return float("nan")
    return float(
        rho_ohm_cm * (L_cm ** 2) / (z0_ohm ** 2) * dzdt_max_ohm_s * te_s
    )


def amplitude_sv(
    rho_ohm_cm: float,
    L_cm: float,
    z0_ohm: float,
    dz_amplitude_ohm: float,
) -> float:
    """Амплитудный (треугольный) вариант оценки УО.

    SV_amp = rho * L^2 / Z0^2 * ΔZ_syst, где ΔZ_syst — размах
    систолической волны ΔZ от максимума до минимума.
    """
    if not np.isfinite(z0_ohm) or z0_ohm <= 0:
        return float("nan")
    return float(rho_ohm_cm * (L_cm ** 2) / (z0_ohm ** 2) * dz_amplitude_ohm)


def _find_b_zero_crossing(drdt: np.ndarray, start: int, neg_peak: int, fallback_signal: np.ndarray) -> int:
    """Ищет последнее пересечение производной + → − перед отрицательным пиком."""
    lo = max(start, 0)
    for j in range(int(neg_peak), lo, -1):
        if drdt[j - 1] > 0 and drdt[j] <= 0:
            return j
    # Резерв: максимум сигнала перед минимумом
    return lo + int(np.argmax(fallback_signal[lo:neg_peak + 1]))


def compute_kubicek_cycles(
    rheo_filtered_mohm: np.ndarray,
    base_filtered_ohm: np.ndarray,
    peaks: ECGPeaks,
    fs: float,
    cfg: dict[str, Any],
) -> KubicekResult:
    """Рассчитывает параметры Кубичека для каждого R–R-цикла."""
    kcfg = cfg["kubicek"]
    qcfg = cfg["quality"]
    rheo_unit = str(kcfg.get("rheo_unit", "mOhm"))
    scale = _to_ohm_scale(rheo_unit)
    is_derivative = str(kcfg.get("rheo_signal_type", "delta_z")).lower() == "dzdt"

    rheo = np.asarray(rheo_filtered_mohm, dtype=float) * scale
    base = np.asarray(base_filtered_ohm, dtype=float)
    n = len(rheo)
    fs = float(fs)
    rho = float(kcfg["rho_ohm_cm"])
    L = float(kcfg["L_cm"])
    sys_lo, sys_hi = map(float, kcfg["systolic_window_s"])
    deriv_win = _odd_window(float(kcfg["derivative_smoothing_s"]), fs)
    smooth_win = _odd_window(0.12, fs)

    if is_derivative:
        drdt = rheo  # уже Ом/с
        dz = None
    else:
        dz = savgol_filter(rheo, _odd_window(0.12, fs), 3, mode="interp")
        drdt = savgol_filter(rheo, deriv_win, 3, deriv=1, delta=1.0 / fs, mode="interp")

    rr_all = np.diff(peaks.times_s)
    rows: list[dict[str, Any]] = []
    for i in range(len(peaks) - 1):
        p = int(peaks.indices[i])
        pn = int(peaks.indices[i + 1])
        rr = float((pn - p) / fs)
        t_r = float(peaks.times_s[i])
        if pn - p < int(0.35 * fs):
            continue

        # Окно поиска систолического минимума
        a = p + int(round(sys_lo * fs))
        b = min(pn - int(round(0.03 * fs)), p + int(round(sys_hi * fs)))
        if b - a < 3:
            continue

        if is_derivative:
            # dZ/dt: отрицательный пик и переходы через ноль
            nk = a + int(np.argmin(drdt[a:b]))
            b_pt = _find_b_zero_crossing(drdt, p + int(round(float(kcfg.get("b_search_start_s", 0.0)) * fs)), nk, -drdt)
            # X — первое пересечение нуля после отрицательного пика
            x_pt = None
            for j in range(nk + 1, min(pn, p + int(round(0.55 * fs)))):
                if drdt[j - 1] <= 0 and drdt[j] > 0:
                    x_pt = j
                    break
            if x_pt is None:
                x_pt = min(pn - 1, nk + int(round(0.15 * fs)))
            k_pt = x_pt
            te = (k_pt - b_pt) / fs
            dmax = float(-np.min(drdt[b_pt:k_pt + 1]))
            # Площадь отрицательной волны dZ/dt = размах ΔZ
            amp = float(np.trapz(-drdt[b_pt:k_pt + 1], dx=1.0 / fs))
            b2_pt = b_pt
            te_alt = te
            dz_at_b = 0.0
            dz_at_k = -amp
        else:
            assert dz is not None
            k_pt = a + int(np.argmin(dz[a:b]))
            da = p + int(round(float(kcfg.get("b_search_start_s", 0.0)) * fs))
            db = max(da + 2, k_pt)
            nk = da + int(np.argmin(drdt[da:db]))
            b_pt = _find_b_zero_crossing(drdt, da, nk, dz)
            if b_pt >= k_pt:
                b_pt = da + int(np.argmax(dz[da:k_pt]))
            te = (k_pt - b_pt) / fs
            dmax = float(-np.min(drdt[b_pt:k_pt + 1]))
            # Альтернативное начало — максимум ΔZ перед минимумом
            b2_pt = da + int(np.argmax(dz[da:k_pt]))
            te_alt = (k_pt - b2_pt) / fs
            amp = float(dz[b2_pt] - dz[k_pt])
            dz_at_b = float(dz[b_pt])
            dz_at_k = float(dz[k_pt])

        z0 = float(np.median(base[p:pn]))
        z0_wide = float(np.median(base[max(0, p - int(5 * fs)) : min(n, pn + int(5 * fs))]))
        sv1 = kubicek_sv(rho, L, z0, dmax, te)
        sv2 = amplitude_sv(rho, L, z0, amp)
        sv1_norm = sv1 / (L ** 2) if L > 0 else np.nan
        sv2_norm = sv2 / (L ** 2) if L > 0 else np.nan

        rr_ratio = _local_rr_ratio(rr_all, i)
        base_seg = base[p:pn]
        rheo_seg = rheo[p:pn]
        drdt_seg = drdt[p:pn]
        base_range = float(np.ptp(base_seg)) if len(base_seg) else np.nan
        base_max_diff = float(np.max(np.abs(np.diff(base_seg)))) if len(base_seg) > 1 else np.nan
        rheo_ptp = float(np.ptp(rheo_seg)) if len(rheo_seg) else np.nan
        # Максимальная производная вне систолического окна
        mask_out = np.ones(len(drdt_seg), dtype=bool)
        mask_out[max(0, b_pt - p) : min(len(mask_out), k_pt - p + 1)] = False
        outside_max = float(np.max(np.abs(drdt_seg[mask_out]))) if mask_out.any() else 0.0

        q_rr = not (float(qcfg["rr_min_s"]) <= rr <= float(qcfg["rr_max_s"]))
        q_ectopic = bool(
            np.isfinite(rr_ratio)
            and (rr_ratio < float(cfg["ecg"].get("ectopic_rr_low", 0.75))
                 or rr_ratio > float(cfg["ecg"].get("ectopic_rr_high", 1.30)))
        )
        q_te = not (float(qcfg["te_min_s"]) <= te <= float(qcfg["te_max_s"]))
        q_dzdt = not (float(qcfg["dzdt_min_ohm_s"]) <= dmax <= float(qcfg["dzdt_max_ohm_s"]))
        q_z0 = not (float(qcfg["z0_min_ohm"]) <= z0 <= float(qcfg["z0_max_ohm"]))
        q_base = (base_range > float(qcfg["base_step_threshold_ohm"])) or (
            base_max_diff > float(qcfg["base_diff_threshold_ohm"])
        )
        q_rheo = (rheo_ptp > float(qcfg["rheo_ptp_threshold_ohm"])) or (
            outside_max > float(qcfg["rheo_derivative_ratio"]) * max(dmax, 1e-9)
        )

        rows.append(
            {
                "cycle_id": i,
                "peak_index": p,
                "r_peak_id": i,
                "t_r_s": t_r,
                "t_next_s": float(peaks.times_s[i + 1]),
                "rr_s": rr,
                "hr_bpm": 60.0 / rr if rr > 0 else np.nan,
                "rr_ratio": rr_ratio,
                "z0_ohm": z0,
                "z0_wide_ohm": z0_wide,
                "dzdt_max_ohm_s": dmax,
                "te_s": te,
                "te_alt_s": te_alt,
                "te_diff_ms": (te - te_alt) * 1000.0,
                "dz_amplitude_ohm": amp,
                "b_offset_s": (b_pt - p) / fs,
                "x_offset_s": (k_pt - p) / fs,
                "dz_at_b_ohm": dz_at_b,
                "dz_at_x_ohm": dz_at_k,
                "base_range_ohm": base_range,
                "base_max_diff_ohm": base_max_diff,
                "rheo_ptp_ohm": rheo_ptp,
                "derivative_outside_max_ohm_s": outside_max,
                "rho_ohm_cm": rho,
                "L_cm": L,
                "sv1_ml": sv1,
                "sv2_ml": sv2,
                "sv1_norm_ml_cm2": sv1_norm,
                "sv2_norm_ml_cm2": sv2_norm,
                "q_rr": bool(q_rr),
                "q_ectopic": bool(q_ectopic),
                "q_te": bool(q_te),
                "q_dzdt": bool(q_dzdt),
                "q_z0": bool(q_z0),
                "q_base": bool(q_base),
                "q_rheo": bool(q_rheo),
                "q_sv": False,
            }
        )

    if not rows:
        raise RuntimeError("Не удалось рассчитать ни одного сердечного цикла")

    df = pd.DataFrame(rows)
    # Робастная отбраковка экстремальных SV
    base_mask = ~df[["q_rr", "q_ectopic", "q_te", "q_dzdt", "q_z0", "q_base", "q_rheo"]].any(axis=1)
    if base_mask.sum() >= 10:
        x = df.loc[base_mask, "sv1_ml"].to_numpy()
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med)))
        sigma = 1.4826 * mad if mad > 0 else float(np.std(x))
        k = float(qcfg.get("sv_mad_k", 6.0))
        lower, upper = med - k * sigma, med + k * sigma
        df["q_sv"] = ~df["sv1_ml"].between(lower, upper)
    df["quality"] = ~df[
        ["q_rr", "q_ectopic", "q_te", "q_dzdt", "q_z0", "q_base", "q_rheo", "q_sv"]
    ].any(axis=1)
    reason_cols = ["q_rr", "q_ectopic", "q_te", "q_dzdt", "q_z0", "q_base", "q_rheo", "q_sv"]
    df["exclusion_reason"] = df[reason_cols].apply(
        lambda row: ";".join(c.replace("q_", "") for c, v in row.items() if bool(v)), axis=1
    )

    ensemble = _build_ensemble(rheo, drdt, peaks, df, fs, is_derivative)
    clean = df[df["quality"]]
    summary = {
        "n_cycles": int(len(df)),
        "n_quality": int(len(clean)),
        "fraction_quality": float(len(clean) / len(df)) if len(df) else 0.0,
        "rho_ohm_cm": rho,
        "rho_is_measured": bool(kcfg.get("rho_is_measured", False)),
        "L_cm": L,
        "L_is_measured": bool(kcfg.get("L_is_measured", False)),
        "rheo_signal_type": "dzdt" if is_derivative else "delta_z",
        "rheo_unit": rheo_unit,
        "median_hr_bpm": float(np.nanmedian(clean["hr_bpm"])) if len(clean) else np.nan,
        "median_sv1_ml": float(np.nanmedian(clean["sv1_ml"])) if len(clean) else np.nan,
        "mean_sv1_ml": float(np.nanmean(clean["sv1_ml"])) if len(clean) else np.nan,
        "sd_sv1_ml": float(np.nanstd(clean["sv1_ml"], ddof=1)) if len(clean) > 1 else np.nan,
        "median_sv2_ml": float(np.nanmedian(clean["sv2_ml"])) if len(clean) else np.nan,
        "median_te_s": float(np.nanmedian(clean["te_s"])) if len(clean) else np.nan,
        "median_dzdt_max_ohm_s": float(np.nanmedian(clean["dzdt_max_ohm_s"])) if len(clean) else np.nan,
        "median_z0_ohm": float(np.nanmedian(clean["z0_ohm"])) if len(clean) else np.nan,
        "exclusion_counts": {
            col: int(df[col].sum()) for col in reason_cols
        },
    }
    if len(clean) > 2:
        summary["corr_sv1_sv2"] = float(np.corrcoef(clean["sv1_ml"], clean["sv2_ml"])[0, 1])
        summary["mean_diff_sv1_sv2_ml"] = float(np.mean(clean["sv1_ml"] - clean["sv2_ml"]))
    LOGGER.info(
        "Кубичек: %d циклов, качественных %d (%.1f%%), медиана SV=%.1f мл при L=%.1f см",
        summary["n_cycles"], summary["n_quality"], 100 * summary["fraction_quality"],
        summary["median_sv1_ml"], L,
    )
    return KubicekResult(
        cycles=df,
        ensemble=ensemble,
        summary=summary,
        dz_ohm=dz,
        drdt_ohm_s=drdt,
    )


def _build_ensemble(
    rheo_ohm: np.ndarray,
    drdt: np.ndarray,
    peaks: ECGPeaks,
    cycles: pd.DataFrame,
    fs: float,
    is_derivative: bool,
) -> dict[str, np.ndarray]:
    """Средний кардиогенный шаблон ΔZ и dZ/dt по качественным циклам."""
    pre = int(round(0.20 * fs))
    post = int(round(0.60 * fs))
    n = len(rheo_ohm)
    t_rel = np.arange(-pre, post) / fs
    good_ids = cycles.loc[cycles["quality"], "peak_index"].to_numpy()
    good_ids = [int(p) for p in good_ids if pre <= p < n - post]
    if len(good_ids) > 400:
        rng = np.random.default_rng(0)
        good_ids = rng.choice(np.asarray(good_ids), size=400, replace=False).tolist()
    if len(good_ids) == 0:
        return {"t_s": t_rel}
    dz_windows = []
    drdt_windows = []
    for p in good_ids:
        p = int(p)
        dz_windows.append(rheo_ohm[p - pre : p + post])
        drdt_windows.append(drdt[p - pre : p + post])
    dz = np.stack(dz_windows)
    dr = np.stack(drdt_windows)
    # Для производной восстанавливать ΔZ не будем: показываем только dZ/dt
    out = {
        "t_s": t_rel,
        "dzdt_mean_ohm_s": dr.mean(axis=0),
        "dzdt_p10_ohm_s": np.percentile(dr, 10, axis=0),
        "dzdt_p90_ohm_s": np.percentile(dr, 90, axis=0),
        "n_cycles": np.array([len(good_ids)]),
    }
    if not is_derivative:
        out.update(
            {
                "dz_mean_ohm": dz.mean(axis=0),
                "dz_p10_ohm": np.percentile(dz, 10, axis=0),
                "dz_p90_ohm": np.percentile(dz, 90, axis=0),
            }
        )
    return out


def sensitivity_table(result: KubicekResult, cfg: dict[str, Any]) -> pd.DataFrame:
    """Средний/медианный SV для разных L и rho (без повторного пересчёта цикла)."""
    kcfg = cfg["kubicek"]
    clean = result.cycles[result.cycles["quality"]]
    if len(clean) == 0:
        return pd.DataFrame()
    rows = []
    for L in map(float, kcfg["L_sensitivity_cm"]):
        for rho in map(float, kcfg["rho_sensitivity_ohm_cm"]):
            # SV пропорционален rho * L^2
            factor = (rho / float(kcfg["rho_ohm_cm"])) * (L / float(kcfg["L_cm"])) ** 2
            sv1 = clean["sv1_ml"].to_numpy() * factor
            sv2 = clean["sv2_ml"].to_numpy() * factor
            rows.append(
                {
                    "L_cm": L,
                    "rho_ohm_cm": rho,
                    "n": int(len(clean)),
                    "sv1_mean_ml": float(np.mean(sv1)),
                    "sv1_sd_ml": float(np.std(sv1, ddof=1)),
                    "sv1_median_ml": float(np.median(sv1)),
                    "sv2_mean_ml": float(np.mean(sv2)),
                    "sv2_median_ml": float(np.median(sv2)),
                    "sv1_norm_mean_ml_cm2": float(np.mean(clean["sv1_norm_ml_cm2"])),
                }
            )
    return pd.DataFrame(rows)
