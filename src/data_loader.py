"""Загрузка, проверка и паспортизация исходной записи.

Исходный CSV не изменяется. Названия каналов приводятся к внутренним именам
по регулярным выражениям, поскольку в файле единицы измерения записаны
повреждённой кодировкой (например, ``RHEO_1_m?é`` вместо ``RHEO_1_mΩ``).
"""
from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

# Порядок важен: latin-1 читает любые байты и используется как последний резерв.
_ENCODINGS = ("utf-8-sig", "cp1251", "latin-1")


@dataclass
class SignalData:
    """Числовые сигналы записи в единицах, указанных в названиях каналов."""

    time_s: np.ndarray
    rheo_mohm: np.ndarray
    base_ohm: np.ndarray
    ecg_v: np.ndarray
    fs_hz: float
    source_path: Path
    column_map: dict[str, str]
    raw_columns: list[str]
    aux: dict[str, np.ndarray] = field(default_factory=dict)
    t0_s: float = 0.0
    n_rows: int = 0
    duration_s: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.n_rows = int(len(self.time_s))
        self.duration_s = float(self.time_s[-1] - self.time_s[0]) if self.n_rows else 0.0


def _read_header(path: Path, encoding: str, nbytes: int = 65536) -> str:
    with path.open("rb") as fh:
        raw = fh.read(nbytes)
    return raw.decode(encoding, errors="strict")


def _detect_encoding(path: Path) -> str:
    for enc in _ENCODINGS:
        try:
            _read_header(path, enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_delimiter(path: Path, encoding: str) -> str:
    try:
        sample = _read_header(path, encoding, 8192)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return dialect.delimiter
    except csv.Error:
        return ","


def _normalise_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("ω", "ohm")
        .replace("ом", "ohm")
        .replace(" ", "_")
    )


def _find_column(columns: list[str], pattern: str, required: bool = True) -> str | None:
    import re

    regex = re.compile(pattern, flags=re.IGNORECASE)
    matches = [c for c in columns if regex.search(_normalise_name(c))]
    if not matches:
        if required:
            raise KeyError(
                f"Не найден обязательный столбец по шаблону '{pattern}'. "
                f"Доступные столбцы: {columns}"
            )
        return None
    # Предпочитаем более точное совпадение (короткое имя)
    matches.sort(key=lambda s: (len(s), s))
    return matches[0]


def _build_column_map(columns: list[str]) -> dict[str, str]:
    """Сопоставляет исходные названия внутренним именам каналов."""
    mapping: dict[str, str] = {}
    time_col = _find_column(columns, r"^time([_\-]?s)?$")
    rheo_col = _find_column(columns, r"rheo[\-_]?1(?![0-9])")
    base_col = _find_column(columns, r"base[\-_]?1(?![0-9])")
    ecg_col = _find_column(columns, r"ecg")
    mapping["time"] = time_col
    mapping["rheo"] = rheo_col
    mapping["base"] = base_col
    mapping["ecg"] = ecg_col

    aux_patterns = {
        "rheo_2": r"rheo[\-_]?2(?![0-9])",
        "base_2": r"base[\-_]?2(?![0-9])",
        "qs_1": r"qs[\-_]?1(?![0-9])",
        "qs_2": r"qs[\-_]?2(?![0-9])",
    }
    for key, pattern in aux_patterns.items():
        col = _find_column(columns, pattern, required=False)
        if col is not None and col not in mapping.values():
            mapping[key] = col
    return mapping


def _to_float(series: pd.Series, name: str, warnings: list[str]) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    bad = ~np.isfinite(values)
    n_bad = int(bad.sum())
    if n_bad:
        warnings.append(f"{name}: обнаружено {n_bad} нечисловых/неконечных значений")
        if n_bad > 0.001 * len(values):
            raise ValueError(f"{name}: слишком много пропусков ({n_bad} из {len(values)})")
        # Линейная интерполяция только для небольшого числа пропусков
        idx = np.arange(len(values))
        good = ~bad
        if good.sum() >= 2:
            values[bad] = np.interp(idx[bad], idx[good], values[good])
        else:
            raise ValueError(f"{name}: недостаточно корректных значений для интерполяции")
    return values


def _make_uniform_time(
    time_s: np.ndarray,
    signals: dict[str, np.ndarray],
    warnings: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray], float, float]:
    """Проверяет равномерность временной сетки; при необходимости пересэмплирует."""
    if len(time_s) < 3:
        raise ValueError("Запись содержит менее трёх отсчётов")
    dt = np.diff(time_s)
    med_dt = float(np.median(dt))
    if med_dt <= 0:
        raise ValueError("Временная шкала не возрастает")
    fs = 1.0 / med_dt
    max_dev = float(np.max(np.abs(dt - med_dt)))
    t0 = float(time_s[0])
    if max_dev > 1e-4 * med_dt:
        warnings.append(
            f"Неравномерная временная сетка: максимальное отклонение dt={max_dev:.3e} с; "
            "выполнена линейная интерполяция на равномерную сетку."
        )
        n = int(round((time_s[-1] - time_s[0]) / med_dt)) + 1
        uniform_t = time_s[0] + np.arange(n) * med_dt
        uniform_signals = {}
        for name, values in signals.items():
            uniform_signals[name] = np.interp(uniform_t, time_s, values)
        return uniform_t, uniform_signals, fs, t0
    return time_s.copy(), signals, fs, t0


def read_raw_csv(path: str | Path) -> SignalData:
    """Читает исходный CSV, проверяет столбцы и приводит временную сетку."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Исходный CSV не найден: {path}")

    encoding = _detect_encoding(path)
    delimiter = _detect_delimiter(path, encoding)
    LOGGER.info("Чтение %s (кодировка=%s, разделитель=%r)", path.name, encoding, delimiter)

    df = pd.read_csv(path, encoding=encoding, sep=delimiter)
    if df.empty:
        raise ValueError(f"CSV пуст: {path}")
    raw_columns = [str(c) for c in df.columns]
    column_map = _build_column_map(raw_columns)

    warnings: list[str] = []
    # Дубликаты столбцов после нормализации недопустимы
    selected = [column_map[k] for k in ("time", "rheo", "base", "ecg")]
    if len(set(selected)) != 4:
        raise ValueError(f"Столбцы каналов не уникальны: {selected}")

    time_raw = _to_float(df[column_map["time"]], "TIME", warnings)
    signals = {
        "rheo": _to_float(df[column_map["rheo"]], "RHEO_1", warnings),
        "base": _to_float(df[column_map["base"]], "BASE_1", warnings),
        "ecg": _to_float(df[column_map["ecg"]], "ECG", warnings),
    }
    aux: dict[str, np.ndarray] = {}
    for key in ("rheo_2", "base_2", "qs_1", "qs_2"):
        if key in column_map:
            aux[key] = _to_float(df[column_map[key]], column_map[key], warnings)

    # Сортировка по времени, если требуется (файл не изменяется)
    if np.any(np.diff(time_raw) <= 0):
        warnings.append("Временная шкала не монотонна; выполнена сортировка по TIME_s.")
        order = np.argsort(time_raw, kind="stable")
        time_raw = time_raw[order]
        signals = {k: v[order] for k, v in signals.items()}
        aux = {k: v[order] for k, v in aux.items()}

    time_s, signals, fs, t0 = _make_uniform_time(time_raw, signals, warnings)
    if t0 != 0.0:
        warnings.append(f"Время начинается с {t0:.6f} с; шкала сдвинута к нулю.")
        time_s = time_s - t0

    # Эвристические проверки единиц: не заменяют явные единицы из заголовка,
    # но предупреждают о возможном масштабировании.
    base_med = float(np.nanmedian(np.abs(signals["base"])))
    if base_med > 1000.0:
        warnings.append(
            "BASE_1 имеет медиану > 1000; похоже, значения записаны в мОм. "
            "Для расчёта Z0 выполняется деление на 1000."
        )
        signals["base"] = signals["base"] / 1000.0
    rheo_p99 = float(np.nanpercentile(np.abs(signals["rheo"]), 99))
    if rheo_p99 < 1.0:
        warnings.append(
            "RHEO_1 имеет амплитуду < 1; возможно, значения уже в Ом, а не в мОм. "
            "Проверьте kubicek.rheo_unit."
        )
    ecg_p99 = float(np.nanpercentile(np.abs(signals["ecg"]), 99))
    if ecg_p99 > 5.0:
        warnings.append(
            "ECG_V имеет амплитуду > 5; похоже, значения записаны в мВ. "
            "Для внутренних расчётов выполняется деление на 1000."
        )
        signals["ecg"] = signals["ecg"] / 1000.0

    for message in warnings:
        LOGGER.warning(message)

    return SignalData(
        time_s=time_s,
        rheo_mohm=signals["rheo"],
        base_ohm=signals["base"],
        ecg_v=signals["ecg"],
        fs_hz=fs,
        source_path=path,
        column_map=column_map,
        raw_columns=raw_columns,
        aux=aux,
        t0_s=t0,
        warnings=warnings,
    )


def check_sampling(data: SignalData, expected_fs: float, tolerance: float) -> None:
    """Проверяет частоту дискретизации и выводит предупреждение при расхождении."""
    if abs(data.fs_hz - expected_fs) > tolerance:
        msg = (
            f"Фактическая частота дискретизации {data.fs_hz:.3f} Гц отличается "
            f"от ожидаемой {expected_fs:.3f} Гц. Будет использована фактическая."
        )
        LOGGER.warning(msg)
        data.warnings.append(msg)


def channel_summary(data: SignalData) -> pd.DataFrame:
    """Формирует таблицу-паспорт каналов с единицами и статистиками."""
    specs = [
        ("TIME_s", "time_s", "с", "Временная шкала"),
        ("RHEO_1_mΩ", "rheo_mohm", "мОм", "Реограмма, ΔZ (не dZ/dt)"),
        ("BASE_1_Ω", "base_ohm", "Ом", "Базовое сопротивление, Z0"),
        ("ECG_V", "ecg_v", "В", "Электрокардиограмма"),
    ]
    rows: list[dict[str, Any]] = []
    for display, attr, unit, note in specs:
        x = np.asarray(getattr(data, attr), dtype=float)
        rows.append(
            {
                "channel": display,
                "internal_name": attr,
                "unit": unit,
                "n": int(len(x)),
                "missing": int((~np.isfinite(x)).sum()),
                "min": float(np.nanmin(x)),
                "p01": float(np.nanpercentile(x, 1)),
                "median": float(np.nanmedian(x)),
                "mean": float(np.nanmean(x)),
                "std": float(np.nanstd(x)),
                "p99": float(np.nanpercentile(x, 99)),
                "max": float(np.nanmax(x)),
                "note": note,
            }
        )
    for key, x in data.aux.items():
        x = np.asarray(x, dtype=float)
        rows.append(
            {
                "channel": key,
                "internal_name": key,
                "unit": "—",
                "n": int(len(x)),
                "missing": int((~np.isfinite(x)).sum()),
                "min": float(np.nanmin(x)),
                "p01": float(np.nanpercentile(x, 1)),
                "median": float(np.nanmedian(x)),
                "mean": float(np.nanmean(x)),
                "std": float(np.nanstd(x)),
                "p99": float(np.nanpercentile(x, 99)),
                "max": float(np.nanmax(x)),
                "note": "Вспомогательный канал, в расчётах не используется",
            }
        )
    return pd.DataFrame(rows)


def data_passport(data: SignalData) -> dict[str, Any]:
    """Краткие сведения о записи для отчёта."""
    return {
        "file": str(data.source_path),
        "file_size_mb": round(data.source_path.stat().st_size / 1e6, 2),
        "n_rows": data.n_rows,
        "n_columns": len(data.raw_columns),
        "fs_hz": data.fs_hz,
        "dt_ms": 1000.0 / data.fs_hz,
        "duration_s": data.duration_s,
        "duration_min": data.duration_s / 60.0,
        "raw_columns": data.raw_columns,
        "column_map": data.column_map,
        "warnings": data.warnings,
    }


def save_passport(data: SignalData, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "data_passport.csv"
    channel_summary(data).to_csv(path, index=False, encoding="utf-8-sig")
    return path
