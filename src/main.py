"""Единая точка запуска программного комплекса.

Пример:
    python -m src.main
    python -m src.main --config config/config.json
    python -m src.main --input "data/raw/file.csv" --output results
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .alternative_method import comparison_statistics, comparison_table
from .config import (
    config_fingerprint,
    ensure_output_dirs,
    load_config,
    resolve_paths,
)
from .data_loader import (
    check_sampling,
    data_passport,
    read_raw_csv,
    save_passport,
)
from .ecg_segmentation import detect_r_peaks, extract_cycle_fragments, save_peaks
from .kubicek_method import compute_kubicek_cycles, sensitivity_table
from .respiration_analysis import (
    assign_states,
    block_means,
    classify_hold_candidates,
    interval_statistics,
    maneuver_table,
    save_respiration_outputs,
    state_intervals_table,
    state_statistics,
)
from .signal_processing import (
    detect_breath_hold_candidates,
    filter_signals,
    save_filtered_signals,
)
from .statistics import (
    compare_states,
    correlation_analysis,
    cycle_level_sensitivity,
    friedman_sensitivity,
    paired_maneuver_tests,
    save_statistics,
)
from .visualization import generate_all_figures

LOGGER = logging.getLogger("coursework")


def setup_logging(log_path: Path, level: str = "INFO") -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Анализ ЭКГ и импедансной кардиографии")
    parser.add_argument("--config", default=None, help="путь к JSON-конфигурации")
    parser.add_argument("--input", default=None, help="путь к исходному CSV (переопределяет config)")
    parser.add_argument("--output", default=None, help="каталог результатов (переопределяет config)")
    parser.add_argument("--skip-figures", action="store_true", help="не строить графики")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args(argv)


def _public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def _software_versions() -> dict[str, str]:
    import matplotlib
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    }


def _to_serialisable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serialisable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _save_metadata(ctx: dict[str, Any]) -> Path:
    cfg = ctx["cfg"]
    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "program_version": __version__,
        "config_fingerprint": config_fingerprint(cfg),
        "config": _public_config(cfg),
        "software": _software_versions(),
        "input": {
            "path": cfg["_input_path"],
            "size_bytes": Path(cfg["_input_path"]).stat().st_size,
            "mtime": datetime.fromtimestamp(Path(cfg["_input_path"]).stat().st_mtime).isoformat(),
        },
        "data_passport": ctx["data_passport"],
        "r_detection": ctx["peaks"].diagnostics,
        "kubicek_summary": ctx["kubicek"].summary,
        "assumptions": {
            "rho_ohm_cm": float(cfg["kubicek"]["rho_ohm_cm"]),
            "rho_is_measured": bool(cfg["kubicek"]["rho_is_measured"]),
            "L_cm": float(cfg["kubicek"]["L_cm"]),
            "L_is_measured": bool(cfg["kubicek"]["L_is_measured"]),
            "rheo_signal_type": cfg["kubicek"]["rheo_signal_type"],
            "note": "L не содержится в записи. Абсолютные мл — сценарий при принятом L; основная инвариантная величина — SV/L².",
        },
        "state_intervals": cfg["respiration"]["states"],
        "n_cycles_total": int(len(ctx["cycles"])),
        "n_cycles_quality": int(ctx["cycles"]["quality"].sum()),
    }
    path = Path(cfg["_processed_path"]) / "analysis_metadata.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_to_serialisable(meta), fh, ensure_ascii=False, indent=2)
    return path


def _save_tables(ctx: dict[str, Any]) -> None:
    cfg = ctx["cfg"]
    tables = Path(cfg["_tables_path"])
    processed = Path(cfg["_processed_path"])
    tables.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    # Основные таблицы
    ctx["cycles"].to_csv(tables / "cycles.csv", index=False, encoding="utf-8-sig")
    ctx["cycles"].to_csv(processed / "cycles.csv", index=False, encoding="utf-8-sig")
    ctx["peaks"].to_dataframe().to_csv(tables / "r_peaks.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(tables / "r_peaks.csv", processed / "r_peaks.csv")
    ctx["state_stats"].to_csv(tables / "state_statistics.csv", index=False, encoding="utf-8-sig")
    ctx["interval_stats"].to_csv(tables / "interval_statistics.csv", index=False, encoding="utf-8-sig")
    ctx["blocks"].to_csv(tables / "state_block_means.csv", index=False, encoding="utf-8-sig")
    ctx["candidates"].to_csv(tables / "breath_hold_candidates.csv", index=False, encoding="utf-8-sig")
    ctx["intervals"].to_csv(tables / "respiration_intervals.csv", index=False, encoding="utf-8-sig")
    ctx["maneuvers"].to_csv(tables / "maneuver_comparison.csv", index=False, encoding="utf-8-sig")
    ctx["comparison_table"].to_csv(tables / "method_comparison.csv", index=False, encoding="utf-8-sig")
    ctx["sensitivity"].to_csv(tables / "sensitivity_L_rho.csv", index=False, encoding="utf-8-sig")

    # Явное разделение измеренных, расчётных и принятых величин
    parameter_status = pd.DataFrame(
        [
            ("TIME_s", "t", "—", "измерено", "с", "Временная шкала записи"),
            ("RR", "RR", "—", "рассчитано", "с", "Разность времён соседних R-зубцов"),
            ("HR", "HR", "—", "рассчитано", "уд/мин", "60 / RR"),
            ("BASE_1", "Z0", "—", "измерено", "Ом", "Медиана на R–R-цикле"),
            ("RHEO_1", "ΔZ", "—", "измерено", "мОм", "Изменение импеданса, не dZ/dt"),
            ("dZ/dt", "dZ/dt", "—", "рассчитано", "Ом/с", "Производная ΔZ"),
            ("te", "te", "—", "рассчитано", "с", "От B до X; не длительность RR"),
            ("SV1", "SV", "—", "рассчитано", "мл", "Формула Кубичека"),
            ("SV2", "SV_amp", "—", "рассчитано", "мл", "Амплитудный вариант"),
            ("ρ", "rho", float(ctx["cfg"]["kubicek"]["rho_ohm_cm"]), "принято", "Ом·см", "Не измерялось"),
            ("L", "L", float(ctx["cfg"]["kubicek"]["L_cm"]), "принято", "см", "Не измерялось; абсолютные мл — сценарий"),
        ],
        columns=["parameter", "symbol", "value", "status", "unit", "comment"],
    )
    parameter_status.to_csv(tables / "parameter_status.csv", index=False, encoding="utf-8-sig")

    quality_flags = pd.DataFrame(
        [
            {"flag": k, "n_cycles": int(v), "meaning": {
                "q_rr": "RR вне допустимого диапазона",
                "q_ectopic": "эктопический/аномальный RR",
                "q_te": "te вне допустимого диапазона",
                "q_dzdt": "|dZ/dt|max вне допустимого диапазона",
                "q_z0": "Z0 вне допустимого диапазона",
                "q_base": "скачок/нестабильность BASE_1",
                "q_rheo": "артефакт RHEO_1",
                "q_sv": "статистический выброс SV",
            }.get(k, k)}
            for k, v in ctx["kubicek"].summary.get("exclusion_counts", {}).items()
        ]
    )
    quality_flags.to_csv(tables / "quality_flags.csv", index=False, encoding="utf-8-sig")

    # Статистика
    save_statistics(
        ctx["statistics_main"], ctx["statistics_pairs"], ctx["friedman"],
        ctx["cycle_level"], ctx["paired_tests"], ctx["correlations"],
        ctx["statistics_diagnostics"], str(tables),
    )
    # Дублируем ключевые статистические таблицы в processed_data
    for name in ("statistical_tests.csv", "pairwise_comparisons.csv"):
        src = tables / name
        if src.exists():
            shutil.copy2(src, processed / name)

    # Excel-книга
    xlsx = tables / "results_tables.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        sheets = {
            "data_passport": ctx["channel_summary"],
            "cycles": ctx["cycles"],
            "state_statistics": ctx["state_stats"],
            "interval_statistics": ctx["interval_stats"],
            "state_blocks": ctx["blocks"],
            "statistical_tests": ctx["statistics_main"],
            "pairwise": ctx["statistics_pairs"],
            "maneuvers": ctx["maneuvers"],
            "paired_maneuvers": ctx["paired_tests"],
            "method_comparison": ctx["comparison_table"],
            "sensitivity": ctx["sensitivity"],
            "parameter_status": parameter_status,
            "quality_flags": quality_flags,
            "r_peaks": ctx["peaks"].to_dataframe(),
            "breath_holds": ctx["candidates"],
        }
        for sheet, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet[:31], index=False)
    LOGGER.info("Таблицы сохранены: %s", tables)
    LOGGER.info("Excel-книга: %s", xlsx)


def run_pipeline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Выполняет полный конвейер и возвращает контекст результатов."""
    ensure_output_dirs(cfg)
    LOGGER.info("=" * 78)
    LOGGER.info("Запуск анализа: %s", cfg["_input_path"])
    LOGGER.info("Каталог результатов: %s", cfg["_output_path"])

    # 1. Загрузка и паспорт
    data = read_raw_csv(cfg["_input_path"])
    check_sampling(data, float(cfg["sampling"]["expected_fs_hz"]), float(cfg["sampling"]["fs_tolerance_hz"]))
    save_passport(data, cfg["_tables_path"])
    passport = data_passport(data)
    LOGGER.info(
        "Запись: %d отсчётов, fs=%.3f Гц, длительность %.1f с (%.2f мин)",
        data.n_rows, data.fs_hz, data.duration_s, data.duration_s / 60.0,
    )
    for warning in data.warnings:
        LOGGER.warning(warning)

    # 2. Фильтрация
    filtered = filter_signals(data, cfg)
    save_filtered_signals(filtered, Path(cfg["_processed_path"]) / "filtered_signals.npz")

    # 3. R-зубцы
    peaks = detect_r_peaks(filtered.ecg_detection_v, filtered.fs_hz, cfg)
    save_peaks(peaks, cfg["_tables_path"])

    # Фрагменты всех циклов (для повторного анализа/визуальной проверки)
    t_rel, valid_peak_idx, fragments = extract_cycle_fragments(
        {
            "rheo_raw_mohm": filtered.rheo_raw_mohm,
            "rheo_filtered_mohm": filtered.rheo_filtered_mohm,
            "base_filtered_ohm": filtered.base_filtered_ohm,
            "ecg_filtered_v": filtered.ecg_filtered_v,
        },
        peaks.indices,
        filtered.fs_hz,
    )
    np.savez_compressed(
        Path(cfg["_processed_path"]) / "cycle_fragments.npz",
        time_rel_s=t_rel,
        peak_indices=valid_peak_idx,
        **{k: v.astype(np.float32) for k, v in fragments.items()},
    )
    LOGGER.info("Сохранены фрагменты %d циклов", len(valid_peak_idx))

    # 4. Кубичек и альтернативный метод
    kubicek = compute_kubicek_cycles(
        filtered.rheo_filtered_mohm, filtered.base_filtered_ohm, peaks, filtered.fs_hz, cfg
    )
    comp = comparison_statistics(kubicek.cycles)
    comp_table = comparison_table(kubicek.cycles)
    sens = sensitivity_table(kubicek, cfg)

    # 5. Дыхательные состояния
    states = cfg["respiration"]["states"]
    labels = cfg["respiration"]["state_labels"]
    candidate_rows = detect_breath_hold_candidates(
        filtered.resp_amp_time_s,
        filtered.resp_amp_mohm,
        float(cfg["respiration"]["auto_hold_threshold_mohm"]),
        float(cfg["respiration"]["auto_hold_min_duration_s"]),
        float(cfg["respiration"].get("auto_hold_merge_gap_s", 2.0)),
    )
    candidates = classify_hold_candidates(candidate_rows, data.time_s, filtered.base_filtered_ohm)
    cycles = assign_states(kubicek.cycles, states, float(cfg["respiration"]["guard_s"]))
    cycles["state_label"] = cycles["state"].map(labels).fillna(labels.get("other", "other"))

    state_stats = state_statistics(cycles, states, labels, int(cfg.get("random_seed", 0)))
    interval_stats = interval_statistics(cycles, states, labels, float(cfg["respiration"]["guard_s"]))
    blocks = block_means(cycles, float(cfg["respiration"]["block_s"]), int(cfg["respiration"]["min_cycles_per_block"]))
    maneuvers = maneuver_table(cycles, states, labels)
    intervals = state_intervals_table(states, labels)

    # 6. Статистика
    statistics_main, statistics_pairs, diagnostics = compare_states(
        blocks, labels, seed=int(cfg.get("random_seed", 0))
    )
    friedman = (
        friedman_sensitivity(blocks, labels)
        if cfg["respiration"].get("enable_friedman_sensitivity", True)
        else pd.DataFrame()
    )
    cycle_level = cycle_level_sensitivity(cycles, labels)
    paired_tests = paired_maneuver_tests(maneuvers)
    correlations = correlation_analysis(cycles)
    save_respiration_outputs(candidates, intervals, state_stats, blocks, maneuvers, cfg["_tables_path"])

    ctx: dict[str, Any] = {
        "cfg": cfg,
        "data": data,
        "filtered": filtered,
        "peaks": peaks,
        "kubicek": kubicek,
        "cycles": cycles,
        "states": states,
        "labels": labels,
        "colors": cfg["respiration"]["state_colors"],
        "state_stats": state_stats,
        "interval_stats": interval_stats,
        "blocks": blocks,
        "candidates": candidates,
        "intervals": intervals,
        "maneuvers": maneuvers,
        "comparison": comp,
        "comparison_table": comp_table,
        "sensitivity": sens,
        "statistics_main": statistics_main,
        "statistics_pairs": statistics_pairs,
        "statistics_diagnostics": diagnostics,
        "friedman": friedman,
        "cycle_level": cycle_level,
        "paired_tests": paired_tests,
        "correlations": correlations,
        "data_passport": passport,
        "channel_summary": pd.read_csv(Path(cfg["_tables_path"]) / "data_passport.csv"),
    }

    _save_tables(ctx)
    _save_metadata(ctx)

    # 7. Графики
    if not cfg.get("_skip_figures", False):
        failures = generate_all_figures(ctx)
        ctx["figure_failures"] = failures
    else:
        ctx["figure_failures"] = []

    # 8. Отчёт
    from .report import generate_report

    report_path = generate_report(ctx)
    LOGGER.info("Отчёт: %s", report_path)
    return ctx


def print_summary(ctx: dict[str, Any]) -> None:
    kb = ctx["kubicek"]
    peaks = ctx["peaks"]
    print("\n" + "=" * 78)
    print("КРАТКИЙ ИТОГ")
    print("=" * 78)
    print(f"Файл: {ctx['data'].source_path.name}")
    print(f"Записей: {ctx['data'].n_rows}; fs={ctx['data'].fs_hz:.1f} Гц; длительность={ctx['data'].duration_s:.1f} с")
    print(f"R-зубцов: {len(peaks)}; медиана ЧСС={peaks.diagnostics['median_hr_bpm']:.1f} уд/мин")
    print(
        f"Циклов: {kb.summary['n_cycles']}; качественных: {kb.summary['n_quality']} "
        f"({100*kb.summary['fraction_quality']:.1f}%)"
    )
    print(
        f"SV (Кубичек, L={kb.summary['L_cm']:.0f} см): "
        f"{kb.summary['mean_sv1_ml']:.1f} ± {kb.summary['sd_sv1_ml']:.1f} мл; "
        f"медиана {kb.summary['median_sv1_ml']:.1f} мл"
    )
    print(f"SV (амплитудный): медиана {kb.summary['median_sv2_ml']:.1f} мл")
    print("Дыхательные состояния:")
    for _, row in ctx["state_stats"].iterrows():
        print(
            f"  {row['state_label']}: n={int(row['n_quality'])}, "
            f"HR {row['hr_mean']:.1f}±{row['hr_sd']:.1f}, "
            f"SV {row['sv1_mean']:.1f}±{row['sv1_sd']:.1f} мл"
        )
    print("Основные тесты:")
    for _, row in ctx["statistics_main"].iterrows():
        if pd.notna(row.get("p_value", np.nan)):
            print(f"  {row['endpoint']}: {row['test']}, p={row['p_value']:.4g}")
    if ctx.get("figure_failures"):
        print("Не построены рисунки:", ", ".join(ctx["figure_failures"]))
    print(f"Результаты: {ctx['cfg']['_output_path']}")
    print("=" * 78 + "\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.input:
        cfg["input_csv"] = args.input
    if args.output:
        cfg["output_dir"] = args.output
    cfg = resolve_paths(cfg)
    cfg["_skip_figures"] = bool(args.skip_figures)
    ensure_output_dirs(cfg)
    setup_logging(Path(cfg["_output_path"]) / "pipeline.log", args.log_level)
    try:
        ctx = run_pipeline(cfg)
        print_summary(ctx)
        return 0
    except Exception as exc:
        LOGGER.exception("Критическая ошибка: %s", exc)
        print(f"\nОШИБКА: {exc}\nПодробности в {Path(cfg['_output_path']) / 'pipeline.log'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
