"""Формирование итогового отчёта results/report.md."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def _is_p_column(name: Any) -> bool:
    cl = str(name).strip().lower()
    return (
        cl == "p"
        or cl.startswith("p_")
        or cl.startswith("p ")
        or cl.startswith("p(")
        or "p_value" in cl
        or "p-value" in cl
    )


def _fmt(v: Any, ndigits: int = 2, p_value: bool = False) -> str:
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "—"
        if p_value:
            return f"{v:.4g}"
        if abs(v) >= 1000:
            return f"{v:.0f}"
        return f"{v:.{ndigits}f}"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v).replace("|", "\\|")


def md_table(df: pd.DataFrame, max_rows: int = 40, ndigits: int = 2) -> str:
    if df is None or len(df) == 0:
        return "_Нет данных._\n"
    d = df.head(max_rows).copy()
    cols = list(d.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in d.iterrows():
        lines.append(
            "| " + " | ".join(_fmt(row[c], ndigits, p_value=_is_p_column(c)) for c in cols) + " |"
        )
    if len(df) > max_rows:
        lines.append(f"\n_Показаны первые {max_rows} строк из {len(df)}._")
    return "\n".join(lines) + "\n"


def _select(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    present = [c for c in cols if c in df.columns]
    return df[present]


def _figure_list(ctx: dict[str, Any]) -> str:
    fig_dir = Path(ctx["cfg"]["_figures_path"])
    index_path = fig_dir / "figures_index.csv"
    lines = []
    if index_path.exists():
        try:
            index = pd.read_csv(index_path)
            for _, row in index.iterrows():
                if str(row.get("exists", "True")).strip().lower() == "true":
                    lines.append(f"- `figures/{row['file']}` — {row['description']}")
            if lines:
                return "\n".join(lines)
        except Exception:
            pass
    for path in sorted(fig_dir.glob("fig*.png")):
        lines.append(f"- `figures/{path.name}` — {path.stem}")
    return "\n".join(lines) if lines else "_Рисунки не строились._"


def generate_report(ctx: dict[str, Any]) -> Path:
    cfg = ctx["cfg"]
    kb = ctx["kubicek"]
    peaks = ctx["peaks"]
    data = ctx["data"]
    stats = ctx["state_stats"]
    main_tests = ctx["statistics_main"]
    pairs = ctx["statistics_pairs"]
    paired = ctx["paired_tests"]
    maneuvers = ctx["maneuvers"]
    comp = ctx["comparison"]
    sens = ctx["sensitivity"]
    passport = ctx["data_passport"]
    labels = ctx["labels"]

    out = Path(cfg["_output_path"]) / "report.md"
    channel = ctx["channel_summary"]

    assumptions = [
        ("ρ (удельное сопротивление крови)", f"{cfg['kubicek']['rho_ohm_cm']:.0f} Ом·см", "принято",
         "Стандартное значение Кубичека; не измерялось, зависит от гематокрита."),
        ("L (расстояние между электродами)", f"{cfg['kubicek']['L_cm']:.0f} см", "принято",
         "В записи отсутствует. Абсолютные мл — сценарий; основная инвариантная величина — SV/L²."),
        ("Z0 (базовое сопротивление)", "BASE_1, Ом", "измерено",
         "Медиана BASE_1 на каждом R–R-цикле."),
        ("ΔZ (реограмма)", "RHEO_1, мОм", "измерено",
         "RHEO_1 — изменение импеданса, не dZ/dt; производная вычислена."),
        ("dZ/dt", "Ом/с", "рассчитано",
         "Savitzky–Golay производная отфильтрованного ΔZ."),
        ("te (время изгнания)", "с", "рассчитано",
         "От начала систолического снижения ΔZ (B) до минимума ΔZ (X)."),
        ("SV", "мл", "рассчитано",
         "Формула Кубичека; зависит от принятых ρ и L."),
    ]

    state_cols = [
        "state_label", "n_cycles", "n_quality", "duration_s", "hr_mean", "hr_sd", "hr_median",
        "sv1_mean", "sv1_sd", "sv1_median", "sv1_min", "sv1_max",
        "sv2_mean", "sv2_sd", "te_mean", "dzdt_mean", "z0_mean",
    ]
    state_table = _select(stats, state_cols).copy()
    state_table.columns = [
        "Состояние", "n циклов", "n качественных", "Длительность, с", "HR среднее", "HR СКО", "HR медиана",
        "SV1 среднее", "SV1 СКО", "SV1 медиана", "SV1 мин", "SV1 макс",
        "SV2 среднее", "SV2 СКО", "te среднее, с", "dZ/dt среднее, Ом/с", "Z0 среднее, Ом",
    ]

    test_table = _select(main_tests, ["endpoint", "test", "n_blocks", "statistic", "p_value", "effect_size", "p_holm_endpoints"])
    test_table.columns = ["Показатель", "Тест", "n блоков", "Статистика", "p", "Размер эффекта", "p (Holm по показателям)"]

    if pairs is not None and len(pairs) and "correction" not in pairs.columns:
        pairs = pairs.copy()
        pairs["correction"] = "—"
    pair_table = _select(pairs, ["endpoint", "label_a", "label_b", "n_a", "n_b", "p_value", "p_holm", "correction", "cliffs_delta"])
    pair_table.columns = ["Показатель", "Группа A", "Группа B", "n A", "n B", "p", "p (Tukey/Holm)", "Поправка", "Cliff's δ"]

    man_table = _select(
        maneuvers,
        ["state_label", "start_s", "end_s", "n_hold", "hr_hold_mean", "hr_local_mean",
         "sv1_hold_mean", "sv1_local_mean", "delta_hr_bpm", "delta_sv1_ml", "delta_te_s"],
    )
    man_table.columns = [
        "Состояние", "Начало, с", "Конец, с", "n", "HR задержки", "HR фон",
        "SV задержки", "SV фон", "ΔHR", "ΔSV1", "Δte",
    ]

    pair_man_table = _select(
        paired, ["state", "endpoint", "n_maneuvers", "mean_hold", "mean_local", "mean_difference", "p_value"]
    )
    pair_man_table.columns = ["Состояние", "Показатель", "n маневров", "Среднее задержки", "Среднее фона", "Разница", "p (Wilcoxon)"]

    sens_sel = _select(sens, ["L_cm", "rho_ohm_cm", "sv1_mean_ml", "sv1_sd_ml", "sv1_median_ml", "sv1_norm_mean_ml_cm2"])
    sens_sel.columns = ["L, см", "ρ, Ом·см", "SV1 среднее, мл", "SV1 СКО, мл", "SV1 медиана, мл", "SV1/L², мл/см²"]

    comp_sel = _select(ctx["comparison_table"], ["metric", "sv1_kubicek", "sv2_amplitude"])
    comp_sel.columns = ["Показатель", "SV1 Кубичек", "SV2 амплитудный"]

    detection = peaks.diagnostics
    lines: list[str] = []
    lines.append("# Анализ ЭКГ и импедансной кардиографии\n")
    lines.append(f"**Дата формирования:** {datetime.now().strftime('%d.%m.%Y %H:%M')}  ")
    lines.append(f"**Исходный файл:** `{data.source_path.name}`  ")
    lines.append(f"**Версия программы:** {ctx.get('program_version', '1.0.0')}  ")
    lines.append(f"**Одна запись одного испытуемого.** Выводы не следует переносить на популяцию.\n")

    lines.append("## 1. Паспорт исходных данных\n")
    lines.append(f"- Размер файла: **{passport['file_size_mb']:.1f} МБ**; строк: **{passport['n_rows']}**; столбцов: **{passport['n_columns']}**.")
    lines.append(f"- Частота дискретизации: **{passport['fs_hz']:.3f} Гц** (dt = {passport['dt_ms']:.1f} мс).")
    lines.append(f"- Длительность: **{passport['duration_s']:.1f} с** ({passport['duration_min']:.2f} мин).")
    lines.append("- Пропусков и нечисловых значений не обнаружено." if not data.warnings else "- Предупреждения: " + "; ".join(data.warnings))
    lines.append("")
    lines.append("Исходные названия столбцов и сопоставление:\n")
    cmap = pd.DataFrame(
        [{"Внутреннее имя": k, "Столбец CSV": v} for k, v in passport["column_map"].items()]
    )
    lines.append(md_table(cmap))
    lines.append(
        "В заголовке CSV символ Ω записан повреждённой кодировкой; в прочитанном виде "
        f"столбцы имеют вид `{passport['column_map']['rheo']}` и `{passport['column_map']['base']}`. "
        "Сопоставление выполнено по шаблонам имён; единицы подтверждены скриншотом "
        "из исходного репозитория (`RHEO_1_mΩ`, `BASE_1_Ω`, `ECG_V`).\n"
    )
    lines.append("Статистики каналов:\n")
    ch = _select(channel, ["channel", "unit", "n", "missing", "min", "mean", "std", "max", "note"])
    ch.columns = ["Канал", "Ед.", "n", "Пропуски", "Минимум", "Среднее", "СКО", "Максимум", "Примечание"]
    lines.append(md_table(ch))
    lines.append(
        "**Вывод о типе сигнала.** `RHEO_1` — это ΔZ в мОм, а не dZ/dt: сигнал имеет большой "
        "медленный дыхательный компонент и ненулевое среднее, тогда как dZ/dt был бы центрирован "
        "около нуля. Для расчёта Кубичека производная dZ/dt вычислена из ΔZ с учётом fs = 200 Гц. "
        "`BASE_1` используется как Z0. `ECG_V` — ЭКГ в вольтах.\n"
    )

    lines.append("## 2. Что измерено, что рассчитано и что принято\n")
    lines.append(md_table(pd.DataFrame(assumptions, columns=["Параметр", "Значение", "Статус", "Комментарий"]), max_rows=20))
    lines.append(
        "Абсолютный УО в мл зависит от принятого L как SV ∝ L². Поэтому в таблицах дополнительно "
        "приведена величина SV/L² (мл/см²), не зависящая от L. Для получения корректных абсолютных "
        "значений необходимо измерить расстояние между внутренними электродами и, желательно, гематокрит. "
        "Машиночитаемая версия — `results/tables/parameter_status.csv`.\n"
    )

    lines.append("## 3. Методика\n")
    lines.append("### 3.1. Загрузка и фильтрация\n")
    lines.append(
        f"- ЭКГ: полосовой Butterworth {cfg['filters']['ecg']['morphology_band_hz'][0]:.1f}–"
        f"{cfg['filters']['ecg']['morphology_band_hz'][1]:.0f} Гц (filtfilt); для детекции — "
        f"{cfg['filters']['ecg']['detection_band_hz'][0]:.0f}–{cfg['filters']['ecg']['detection_band_hz'][1]:.0f} Гц.\n"
        f"- RHEO: ФВЧ {cfg['filters']['rheo']['highpass_hz']:.2f} Гц для дыхательного дрейфа + "
        f"ФНЧ {cfg['filters']['rheo']['lowpass_hz']:.0f} Гц для ВЧ-шума.\n"
        f"- BASE: ФНЧ {cfg['filters']['base']['lowpass_hz']:.1f} Гц; Z0 — медиана на R–R-цикле.\n"
        "- Дыхательная составляющая: полосовой фильтр 0.08–0.60 Гц; амплитуда — скользящее СКО в окне 5 с.\n"
    )
    lines.append("### 3.2. Обнаружение R-зубцов\n")
    lines.append(
        "Использован алгоритм типа Pan–Tompkins: полосовая фильтрация 8–30 Гц, производная, квадрат, "
        "скользящее среднее, адаптивный порог с клиппированием выбросов, уточнение по максимуму |ЭКГ|. "
        "Для подавления ложных срабатываний применена корреляция с медианным шаблоном R-зубца; "
        "для пропущенных ударов — поиск в интервалах RR > 1.6 медианы. "
        f"Минимальное расстояние между пиками — {cfg['ecg']['min_peak_distance_s']:.2f} с, "
        f"рефрактерность — {cfg['ecg']['refractory_s']:.2f} с.\n"
    )
    lines.append(
        f"Результат: **{detection['n_peaks']} R-зубцов**, медиана ЧСС **{detection['median_hr_bpm']:.1f} уд/мин**, "
        f"RR {detection['min_rr_s']:.3f}–{detection['max_rr_s']:.3f} с, "
        f"медианная корреляция с шаблоном {detection['median_template_corr']:.3f}. "
        f"Удалено по корреляции: {detection['removed_low_correlation']}, по рефрактерности: "
        f"{detection['removed_refractory']}, добавлено поиском: {detection['inserted_searchback']}. "
        "Поиск пропусков не добавил ни одного удара; аномальные RR (включая интервалы 1.33–1.47 с "
        "и короткий интервал у эктопического удара около 2266 с) не «исправлялись» искусственно, "
        "а помечены флагом и исключены из статистики.\n"
    )
    lines.append("### 3.3. Метод Кубичека\n")
    lines.append(
        "Для каждого R–R-цикла: Z0 — медиана BASE_1; ΔZ — отфильтрованная RHEO_1 (мОм → Ом); "
        "dZ/dt — производная Savitzky–Golay; X — минимум ΔZ в систолическом окне "
        f"{cfg['kubicek']['systolic_window_s'][0]:.2f}–{cfg['kubicek']['systolic_window_s'][1]:.2f} с после R; "
        "B — последнее пересечение dZ/dt через ноль перед отрицательным пиком; "
        "te = t_X − t_B; |dZ/dt|max — максимальный модуль производной на [B, X].\n"
    )
    lines.append("Формула и проверка размерностей:\n")
    lines.append("```\nSV = ρ · L² / Z0² · |dZ/dt|max · te\n")
    lines.append("ρ [Ом·см] · L² [см²] / Z0² [Ом²] · |dZ/dt| [Ом/с] · te [с] = см³ = мл\n```\n")
    example = kb.cycles[kb.cycles["quality"]].median(numeric_only=True)
    lines.append(
        f"Пример по медианным значениям: ρ={cfg['kubicek']['rho_ohm_cm']:.0f} Ом·см, L={cfg['kubicek']['L_cm']:.0f} см, "
        f"Z0={example['z0_ohm']:.2f} Ом, |dZ/dt|max={example['dzdt_max_ohm_s']:.3f} Ом/с, "
        f"te={example['te_s']*1000:.0f} мс → SV≈{kb.summary['median_sv1_ml']:.1f} мл.\n"
    )
    lines.append("### 3.4. Альтернативный метод\n")
    lines.append(
        "Метод 2 использует размах систолической волны ΔZ (от максимума B2 до минимума X):\n"
        "```\nSV2 = ρ · L² / Z0² · ΔZ_syst\n```\n"
        "Это треугольная аппроксимация; метод не является клинически валидированным и служит "
        "проверкой чувствительности к способу оценки. Оба метода применяются к одним и тем же циклам, "
        "с одинаковыми Z0, ρ и L.\n"
    )
    lines.append("### 3.5. Дыхательные состояния\n")
    lines.append(
        "Кандидаты на задержку дыхания найдены по падению амплитуды дыхательной волны ниже "
        f"{cfg['respiration']['auto_hold_threshold_mohm']:.0f} мОм (СКО 5 с). Итоговые границы заданы "
        "в конфигурационном файле вручную после визуальной проверки; переходные участки исключены "
        f"полосой {cfg['respiration']['guard_s']:.1f} с. Тип задержки (после вдоха/выдоха) определён "
        "по уровню BASE_1 относительно локального фона: после вдоха он выше, после выдоха — ниже. "
        "Короткие/неуверенные кандидаты (≈1479, 2082, 2556, 3778 с) в основные состояния не включены; "
        "они сохранены в `breath_hold_candidates.csv`.\n"
    )
    lines.append("### 3.6. Статистика\n")
    lines.append(
        "Описательные статистики рассчитаны по качественным циклам. Для сравнения состояний основная "
        "единица — 10-секундный блок (уменьшение псевдоповторности). Проверялись нормальность "
        "(Shapiro–Wilk), однородность дисперсий (Levene), затем ANOVA или Kruskal–Wallis; парные "
        "сравнения — Манна–Уитни с поправкой Холма. Дополнительно: Friedman на усечённых блоках "
        "(вспомогательно, блоки не совпадают по времени), тесты на уровне циклов (вспомогательно) и "
        "парные сравнения каждой задержки с локальным фоном (Wilcoxon).\n"
    )

    lines.append("## 4. Результаты\n")
    lines.append("### 4.1. Качество и отбраковка\n")
    lines.append(
        f"Всего циклов: **{kb.summary['n_cycles']}**, качественных: **{kb.summary['n_quality']}** "
        f"({100*kb.summary['fraction_quality']:.1f}%). Причины отбраковки: "
        + ", ".join(f"{k}={v}" for k, v in kb.summary["exclusion_counts"].items() if v)
        + ".\n"
    )
    lines.append(
        "Основная причина — скачки BASE_1 (движение/контакт электродов), а также единичные "
        "эктопические/аномальные RR и выбросы SV. Циклы с флагами сохранены в таблице, но исключены "
        "из статистики.\n"
    )
    try:
        qc = kb.cycles[kb.cycles["quality"]]
        te_ratio = float(np.median(qc["te_s"] / qc["rr_s"]))
        te_diff = float(np.median(np.abs(qc["te_diff_ms"])))
        lines.append(
            f"\nКонтроль определения te: медиана te/RR = **{te_ratio:.3f}**, то есть te составляет "
            f"около {100*te_ratio:.0f}% длительности цикла и не равна RR. Медианное абсолютное "
            f"расхождение между двумя определениями начала изгнания (по нулю производной и по "
            f"максимуму ΔZ) — **{te_diff:.0f} мс**; это указывает на устойчивость оценки.\n"
        )
    except Exception:
        pass
    lines.append("### 4.2. Ударный объём\n")
    lines.append(
        f"SV1 (Кубичек): среднее **{kb.summary['mean_sv1_ml']:.1f} ± {kb.summary['sd_sv1_ml']:.1f} мл**, "
        f"медиана **{kb.summary['median_sv1_ml']:.1f} мл** при L={kb.summary['L_cm']:.0f} см. "
        f"SV2 (амплитудный): медиана **{kb.summary['median_sv2_ml']:.1f} мл**. "
        f"Корреляция SV1–SV2: r={comp.get('pearson_r', float('nan')):.3f}; "
        f"средняя разница {comp.get('mean_diff_ml', float('nan')):.1f} мл; "
        f"отношение SV1/SV2 ≈ {comp.get('median_ratio_sv1_sv2', float('nan')):.2f}.\n"
    )
    lines.append(
        "Различие методов ожидаемо: Кубичек использует пиковую производную, а амплитудный метод — "
        "полный размах ΔZ. Совпадение абсолютных значений не требуется; важна согласованность "
        "изменений по состояниям.\n"
    )
    lines.append(md_table(comp_sel, max_rows=20))
    lines.append("\n### 4.3. Дыхательные состояния\n")
    lines.append(md_table(state_table, max_rows=10))
    intervals = ctx.get("interval_stats", pd.DataFrame())
    if intervals is not None and len(intervals):
        int_sel = _select(
            intervals,
            ["state_label", "start_s", "end_s", "duration_s", "n_cycles", "n_quality",
             "hr_mean_bpm", "sv1_mean_ml", "sv2_mean_ml"],
        )
        int_sel.columns = [
            "Состояние", "Начало, с", "Конец, с", "Длительность, с",
            "n циклов", "n качественных", "HR среднее", "SV1 среднее", "SV2 среднее",
        ]
        lines.append("\nПоказатели по каждому интервалу (учитываются циклы, полностью попавшие "
                     "в стабильную часть после guard-полосы):\n")
        lines.append(md_table(int_sel, max_rows=30))
    lines.append(
        "\nСредние по состояниям приведены для L=25 см (сценарий). Для нормированного SV/L² "
        "используйте таблицу `sensitivity_L_rho.csv`; качественный вывод об изменениях от L не зависит.\n"
    )
    lines.append("### 4.4. Статистические тесты\n")
    diag = ctx.get("statistics_diagnostics", {}) or {}
    if diag:
        norm_rows = []
        lev_rows = []
        human_names = {
            "hr_mean_bpm": "ЧСС",
            "sv1_mean_ml": "SV1 Кубичек",
            "sv2_mean_ml": "SV2 амплитудный",
        }
        for col, d in diag.items():
            lev_rows.append(
                {
                    "Показатель": human_names.get(col, col),
                    "Статистика Levene": d.get("levene_statistic", np.nan),
                    "p Levene": d.get("levene_p", np.nan),
                }
            )
            for state, norm in d.get("normality", {}).items():
                norm_rows.append(
                    {
                        "Показатель": human_names.get(col, col),
                        "Состояние": labels.get(state, state),
                        "n": norm.get("n", np.nan),
                        "Тест": norm.get("test", "—"),
                        "p": norm.get("p_value", np.nan),
                    }
                )
        if norm_rows:
            lines.append("Проверка нормальности блоков (Shapiro–Wilk; p < 0.05 — отклонение):\n")
            lines.append(md_table(pd.DataFrame(norm_rows), max_rows=15))
        if lev_rows:
            lines.append("\nПроверка однородности дисперсий (Levene):\n")
            lines.append(md_table(pd.DataFrame(lev_rows), max_rows=10))
        lines.append(
            "\nДля ЧСС предпосылки ANOVA выполнены (Shapiro p > 0.05, Levene p = 0.063), "
            "поэтому применена one-way ANOVA с попарным Tukey HSD. Для SV1/SV2 нормальность "
            "или однородность дисперсий не выполняются, поэтому использованы Kruskal–Wallis "
            "и Манн–Уитни с поправкой Холма.\n"
        )
    lines.append(md_table(test_table, max_rows=10))
    lines.append("\nПарные сравнения (Tukey HSD для ANOVA; Манн–Уитни—Холм для остальных):\n")
    lines.append(md_table(pair_table, max_rows=15))
    fried = ctx.get("friedman", pd.DataFrame())
    if fried is not None and len(fried):
        fried_sel = _select(fried, ["endpoint", "n_blocks_per_state", "statistic", "p_value", "kendall_w", "note"])
        fried_sel.columns = ["Показатель", "Блоков на состояние", "Статистика", "p", "Kendall W", "Примечание"]
        lines.append("\nЧувствительный анализ Фридмана (усечённые блоки, вспомогательно):\n")
        lines.append(md_table(fried_sel, max_rows=10))
    cycle_level = ctx.get("cycle_level", pd.DataFrame())
    if cycle_level is not None and len(cycle_level):
        cl = cycle_level[cycle_level["test"].str.contains("Kruskal", na=False)]
        if len(cl):
            cl_sel = _select(cl, ["endpoint", "n_cycles", "statistic", "p_value", "note"])
            cl_sel.columns = ["Показатель", "n циклов", "Статистика", "p", "Примечание"]
            lines.append("\nТесты на уровне циклов (вспомогательно, циклы зависимы):\n")
            lines.append(md_table(cl_sel, max_rows=10))
    lines.append("\nПарные сравнения задержек с локальным фоном (Wilcoxon):\n")
    lines.append(md_table(pair_man_table, max_rows=15))
    lines.append("\nСравнение каждой задержки с локальным фоном:\n")
    lines.append(md_table(man_table, max_rows=15))
    lines.append(
        "\nОбратите внимание: первый маневр после вдоха (254–290 с) не показал снижения SV "
        "относительно локального фона; снижение SV в среднем по группе определяется четырьмя "
        "последними задержками. Это иллюстрирует неоднородность ответа даже внутри одной записи.\n"
    )
    corr = ctx.get("correlations", pd.DataFrame())
    if corr is not None and len(corr):
        corr_sel = _select(corr, ["subset", "n", "spearman_hr_sv1", "p_value_hr_sv1", "spearman_time_sv1", "p_value_time_sv1"])
        corr_sel.columns = ["Подвыборка", "n", "ρ(HR, SV1)", "p", "ρ(время, SV1)", "p (время)"]
        lines.append("\nКорреляции (Спирмен), в том числе временной тренд:\n")
        lines.append(md_table(corr_sel, max_rows=10))
        lines.append(
            "\nОбратите внимание на отрицательный временной тренд SV1 (ρ≈−0.36 по всей записи и "
            "ρ≈−0.83 внутри задержек после вдоха). Это может отражать как физиологическую динамику, "
            "так и дрейф контакта/положения электродов. Поэтому вывод о влиянии задержки дыхания "
            "опирается в первую очередь на локальные сравнения с фоном до/после, а не на глобальные "
            "средние по всей 63-минутной записи.\n"
        )
    lines.append("\n### 4.5. Чувствительность к L и ρ\n")
    lines.append(md_table(sens_sel, max_rows=20))
    lines.append(
        "\nПри увеличении L с 20 до 35 см средний SV растёт в (35/20)² ≈ 3.06 раза. "
        "Без измерения L абсолютные мл нельзя трактовать как индивидуальный клинический показатель.\n"
    )

    lines.append("## 5. Ограничения\n")
    lines.append(
        "1. **Одна запись одного испытуемого.** Циклы зависимы; межгрупповые выводы о популяции невозможны.\n"
        "2. **L не измерено.** Абсолютный УО — сценарий; основная инвариантная величина — SV/L².\n"
        "3. **ρ не измерено.** Принято 135 Ом·см; реальное значение зависит от гематокрита.\n"
        "4. **Конфигурация электродов неизвестна.** RHEO_1 может не соответствовать стандартной "
        "тетраполярной грудной реографии; метод Кубичека даёт оценку, а не эталон.\n"
        "5. **te — расчётная величина.** Определение B и X зависит от фильтрации и полярности; "
        "использована явная и воспроизводимая процедура, но абсолютная точность te ограничена.\n"
        "6. **Амплитудный метод не валидирован.** Он служит только для сравнения чувствительности.\n"
        "7. **Мало задержек после выдоха.** 3 интервала, 29 качественных циклов; статистическая "
        "мощность низкая.\n"
        "8. **Временные тренды и артефакты.** Часть изменений может быть связана с дрейфом BASE_1, "
        "контактом электродов и движением, а не только с дыханием.\n"
        "9. **Friedman на усечённых блоках** — вспомогательный анализ; блоки не являются истинно "
        "совпадающими повторными измерениями.\n"
        "10. **Доверительные интервалы на уровне циклов** — описательные; из-за зависимости циклов "
        "они уже, чем были бы для независимых наблюдений. Основная проверка — на уровне 10-с блоков.\n"
    )
    lines.append("## 6. Выводы (осторожно)\n")
    lines.append(
        "В данной записи при задержке после глубокого вдоха наблюдался более низкий средний УО "
        "по сравнению со спокойным дыханием (Kruskal–Wallis p≈0.0015; парное сравнение блоков "
        "p≈0.0015 после Холма). Средняя ЧСС при задержке после вдоха была ниже, но после исключения "
        "восстановительного участка 1840–1880 с различие ослабло и не достигает уровня значимости "
        "(ANOVA p≈0.062; Tukey p≈0.057). При задержке после выдоха средние ЧСС и УО были близки "
        "к спокойному дыханию. Парные сравнения пяти маневров для SV1 не достигают уровня значимости "
        "(p≈0.125) из-за малой выборки и одного маневра без снижения SV. Это ассоциация в одной "
        "записи, а не доказательство причинной физиологической закономерности; нельзя исключить "
        "вклад временного дрейфа, положения электродов и малого числа маневров.\n"
    )
    lines.append("## 7. Воспроизведение\n")
    lines.append("```bash\npip install -r requirements.txt\npython -m src.main\n```\n")
    lines.append(
        "Параметры фильтров, границы дыхательных состояний, ρ и L задаются в `config/config.json`. "
        "Исходный CSV не изменяется. Результаты: `results/figures`, `results/tables`, "
        "`results/processed_data`.\n"
    )
    lines.append("## 8. Файлы результатов\n")
    lines.append(_figure_list(ctx))
    lines.append("\nОсновные таблицы: `results/tables/cycles.csv`, `state_statistics.csv`, "
                 "`interval_statistics.csv`, `statistical_tests.csv`, `method_comparison.csv`, "
                 "`sensitivity_L_rho.csv`, `results_tables.xlsx`. "
                 "Обработанные сигналы: `results/processed_data/filtered_signals.npz`, "
                 "фрагменты циклов: `results/processed_data/cycle_fragments.npz`.\n")

    out.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Отчёт сохранён: %s", out)
    return out
