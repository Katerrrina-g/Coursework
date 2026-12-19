"""Конфигурация программного комплекса.

Параметры читаются из JSON-файла и дополняются значениями по умолчанию.
Все пути разрешаются относительно корня проекта.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"

# Значения по умолчанию. Они же служат схемой для валидации пользовательского JSON.
DEFAULT_CONFIG: dict[str, Any] = {
    "input_csv": "data/raw/2024-10-10 15-58-01 018 rcms.csv",
    "output_dir": "results",
    "random_seed": 20241010,
    "sampling": {
        "expected_fs_hz": 200.0,
        "fs_tolerance_hz": 0.5,
        "time_tolerance_s": 1e-6,
    },
    "columns": {
        "time": "TIME_s",
        "rheo": "RHEO_1",
        "base": "BASE_1",
        "ecg": "ECG_V",
    },
    "filters": {
        "ecg": {
            "morphology_band_hz": [0.5, 40.0],
            "detection_band_hz": [8.0, 30.0],
            "order": 3,
        },
        "rheo": {
            "highpass_hz": 0.55,
            "lowpass_hz": 20.0,
            "order": 3,
            "smoothing_s": 0.12,
        },
        "base": {
            "lowpass_hz": 2.0,
            "order": 3,
        },
        "respiration": {
            "band_hz": [0.08, 0.60],
            "order": 3,
            "amplitude_window_s": 5.0,
        },
    },
    "ecg": {
        "min_peak_distance_s": 0.25,
        "refractory_s": 0.40,
        "detection_window_s": 5.0,
        "threshold_fraction": 0.10,
        "threshold_floor_fraction": 0.02,
        "clip_percentile": 99.5,
        "template_halfwidth_s": 0.12,
        "template_corr_min": 0.35,
        "searchback_rr_factor": 1.6,
        "searchback_corr_min": 0.55,
        "searchback_height_fraction": 0.05,
        "ectopic_rr_low": 0.75,
        "ectopic_rr_high": 1.30,
    },
    "kubicek": {
        "rheo_signal_type": "delta_z",
        "rheo_unit": "mOhm",
        "rho_ohm_cm": 135.0,
        "rho_is_measured": False,
        "L_cm": 25.0,
        "L_is_measured": False,
        "L_sensitivity_cm": [20.0, 25.0, 30.0, 35.0],
        "rho_sensitivity_ohm_cm": [120.0, 135.0, 150.0],
        "systolic_window_s": [0.10, 0.42],
        "b_search_start_s": 0.00,
        "derivative_smoothing_s": 0.15,
        "te_alt_window_s": [0.12, 0.38],
    },
    "quality": {
        "rr_min_s": 0.50,
        "rr_max_s": 1.60,
        "te_min_s": 0.12,
        "te_max_s": 0.38,
        "dzdt_min_ohm_s": 0.20,
        "dzdt_max_ohm_s": 2.00,
        "z0_min_ohm": 15.0,
        "z0_max_ohm": 30.0,
        "base_step_threshold_ohm": 0.50,
        "base_diff_threshold_ohm": 0.20,
        "rheo_ptp_threshold_ohm": 0.50,
        "rheo_derivative_ratio": 3.0,
        "sv_mad_k": 6.0,
    },
    "respiration": {
        "states": {
            "normal": [
                [600.0, 830.0],
                [900.0, 1440.0],
                [1600.0, 1750.0],
                [1880.0, 1925.0],
                [2120.0, 2240.0],
                [2400.0, 2500.0],
                [2700.0, 2900.0],
                [3000.0, 3200.0],
                [3400.0, 3500.0],
            ],
            "hold_inhale": [
                [254.0, 290.0],
                [1793.0, 1831.0],
                [2352.0, 2371.5],
                [2957.0, 2985.0],
                [3263.0, 3290.0],
            ],
            "hold_exhale": [
                [476.0, 493.0],
                [1558.0, 1571.0],
                [3360.0, 3371.0],
            ],
        },
        "state_labels": {
            "normal": "Спокойное дыхание",
            "hold_inhale": "Задержка после вдоха",
            "hold_exhale": "Задержка после выдоха",
            "other": "Прочее / переходы",
        },
        "state_colors": {
            "normal": "#4C72B0",
            "hold_inhale": "#DD8452",
            "hold_exhale": "#55A868",
            "other": "#BBBBBB",
        },
        "guard_s": 2.0,
        "auto_hold_threshold_mohm": 15.0,
        "auto_hold_min_duration_s": 6.0,
        "auto_hold_merge_gap_s": 2.0,
        "block_s": 10.0,
        "min_cycles_per_block": 5,
        "enable_friedman_sensitivity": True,
    },
    "visualization": {
        "dpi": 160,
        "overview_points": 18000,
        "zoom_window_s": 20.0,
        "figsize_wide": [16.0, 8.0],
        "figsize_single": [14.0, 5.0],
        "font_family": "DejaVu Sans",
    },
    "report": {
        "title": "Анализ ЭКГ и импедансной кардиографии",
        "subject_note": "Одна запись одного испытуемого; выводы не следует переносить на популяцию.",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Рекурсивно объединяет словари, не изменяя исходные объекты."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Загружает JSON-конфигурацию и дополняет её значениями по умолчанию."""
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            user_cfg = json.load(fh)
        cfg = deep_merge(DEFAULT_CONFIG, user_cfg)
        LOGGER.info("Конфигурация загружена: %s", path)
    else:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        LOGGER.warning("Файл конфигурации не найден (%s), используются значения по умолчанию", path)
    cfg["_config_path"] = str(path)
    validate_config(cfg)
    return cfg


def _check_range(value: float, name: str, low: float, high: float) -> None:
    if not (low <= float(value) <= high):
        raise ValueError(f"Параметр {name}={value} вне допустимого диапазона [{low}, {high}]")


def validate_config(cfg: dict[str, Any]) -> None:
    """Проверяет ключевые параметры до запуска обработки."""
    f = cfg["filters"]
    for name in ("ecg", "rheo", "base", "respiration"):
        if name not in f:
            raise KeyError(f"В конфигурации отсутствует filters.{name}")
    for key in ("morphology_band_hz", "detection_band_hz"):
        lo, hi = map(float, f["ecg"][key])
        if not (0 < lo < hi):
            raise ValueError(f"filters.ecg.{key} должен содержать 0 < low < high")
    if float(f["ecg"]["detection_band_hz"][1]) >= cfg["sampling"]["expected_fs_hz"] / 2:
        raise ValueError("Верхняя частота фильтра ЭКГ должна быть ниже Найквиста")
    if float(f["rheo"]["highpass_hz"]) <= 0:
        raise ValueError("filters.rheo.highpass_hz должен быть > 0")
    if float(f["rheo"]["lowpass_hz"]) >= cfg["sampling"]["expected_fs_hz"] / 2:
        raise ValueError("filters.rheo.lowpass_hz должен быть ниже Найквиста")
    lo, hi = map(float, f["respiration"]["band_hz"])
    if not (0 < lo < hi):
        raise ValueError("filters.respiration.band_hz должен содержать 0 < low < high")

    q = cfg["quality"]
    _check_range(q["rr_min_s"], "quality.rr_min_s", 0.2, 1.0)
    _check_range(q["rr_max_s"], "quality.rr_max_s", 1.0, 4.0)
    if q["rr_min_s"] >= q["rr_max_s"]:
        raise ValueError("quality.rr_min_s должен быть меньше quality.rr_max_s")
    _check_range(q["te_min_s"], "quality.te_min_s", 0.05, 0.30)
    _check_range(q["te_max_s"], "quality.te_max_s", 0.20, 0.80)
    _check_range(cfg["kubicek"]["rho_ohm_cm"], "kubicek.rho_ohm_cm", 50.0, 250.0)
    _check_range(cfg["kubicek"]["L_cm"], "kubicek.L_cm", 5.0, 60.0)
    if cfg["kubicek"]["rheo_signal_type"] not in {"delta_z", "dzdt"}:
        raise ValueError("kubicek.rheo_signal_type должен быть 'delta_z' или 'dzdt'")

    states = cfg["respiration"]["states"]
    for name, intervals in states.items():
        for interval in intervals:
            if len(interval) != 2 or float(interval[0]) >= float(interval[1]):
                raise ValueError(f"Некорректный интервал состояния {name}: {interval}")
    # Пересечения интервалов недопустимы
    flat = [(float(a), float(b), name) for name, ints in states.items() for a, b in ints]
    flat.sort()
    for (a1, b1, n1), (a2, b2, n2) in zip(flat, flat[1:]):
        if a2 < b1:
            raise ValueError(f"Интервалы состояний пересекаются: {n1} [{a1},{b1}] и {n2} [{a2},{b2}]")


def resolve_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    """Добавляет абсолютные пути, не изменяя исходные строки."""
    cfg = copy.deepcopy(cfg)
    cfg["_project_root"] = str(PROJECT_ROOT)
    cfg["_input_path"] = str((PROJECT_ROOT / cfg["input_csv"]).resolve())
    out = Path(cfg["output_dir"])
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    cfg["_output_path"] = str(out.resolve())
    cfg["_figures_path"] = str((out / "figures").resolve())
    cfg["_tables_path"] = str((out / "tables").resolve())
    cfg["_processed_path"] = str((out / "processed_data").resolve())
    return cfg


def config_fingerprint(cfg: dict[str, Any]) -> str:
    """Хэш значимых параметров для проверки кэша."""
    relevant = {
        k: v for k, v in cfg.items()
        if not k.startswith("_") and k not in {"visualization", "report"}
    }
    payload = json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ensure_output_dirs(cfg: dict[str, Any]) -> None:
    for key in ("_output_path", "_figures_path", "_tables_path", "_processed_path"):
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)
