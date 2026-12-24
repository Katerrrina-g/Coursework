"""Сборка учебного notebook с обзором результатов."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "exploratory_analysis.ipynb"

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
    "# Предварительный анализ ЭКГ и импедансной кардиографии\n\n"
    "Ноутбук использует уже рассчитанные результаты из `results/processed_data` и `results/tables`. "
    "Он не пересчитывает весь конвейер и предназначен для визуальной проверки.\n\n"
    "**Главное:** `RHEO_1` — это ΔZ в мОм, а не dZ/dt. `BASE_1` — базовое сопротивление Z0 в Ом. "
    "Абсолютный УО зависит от принятого L; основная инвариантная величина — SV/L²."
))

cells.append(nbf.v4.new_code_cell(
    "from pathlib import Path\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "\n"
    "ROOT = Path.cwd()\n"
    "if ROOT.name == 'notebooks':\n"
    "    ROOT = ROOT.parent\n"
    "plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 9})\n"
    "print('Корень проекта:', ROOT)"
))

cells.append(nbf.v4.new_markdown_cell("## 1. Загрузка сохранённых результатов"))
cells.append(nbf.v4.new_code_cell(
    "npz = np.load(ROOT / 'results/processed_data/filtered_signals.npz')\n"
    "fs = float(npz['fs_hz'])\n"
    "ecg = npz['ecg_raw_v']\n"
    "rheo = npz['rheo_filtered_mohm']\n"
    "base = npz['base_raw_ohm']\n"
    "t = npz['time_s'] if 'time_s' in npz else np.arange(len(ecg)) / fs\n"
    "cycles = pd.read_csv(ROOT / 'results/tables/cycles.csv')\n"
    "peaks = pd.read_csv(ROOT / 'results/tables/r_peaks.csv')\n"
    "states = pd.read_csv(ROOT / 'results/tables/respiration_intervals.csv')\n"
    "state_stats = pd.read_csv(ROOT / 'results/tables/state_statistics.csv')\n"
    "tests = pd.read_csv(ROOT / 'results/tables/statistical_tests.csv')\n"
    "print(f'fs={fs:.1f} Гц, длительность={t[-1]:.1f} с, циклов={len(cycles)}, R-зубцов={len(peaks)}')\n"
    "state_stats[['state_label','n_quality','hr_mean','hr_sd','sv1_mean','sv1_sd']].round(2)"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 2. Обзор записи и дыхательные состояния\n"
    "Цветовые полосы: синий — спокойное дыхание, оранжевый — задержка после вдоха, "
    "зелёный — задержка после выдоха."
))
cells.append(nbf.v4.new_code_cell(
    "colors = {'normal':'#4C72B0','hold_inhale':'#DD8452','hold_exhale':'#55A868'}\n"
    "labels = dict(zip(state_stats['state'], state_stats['state_label']))\n"
    "fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)\n"
    "step = max(1, len(t)//12000)\n"
    "axes[0].plot(t[::step], rheo[::step], lw=.5, color='tab:blue'); axes[0].set_ylabel('RHEO 0.55–20 Гц, мОм')\n"
    "axes[1].plot(t[::step], base[::step], lw=.5, color='tab:orange'); axes[1].set_ylabel('BASE_1, Ом')\n"
    "axes[2].plot(t[::step], ecg[::step]*1000, lw=.3, color='tab:green'); axes[2].set_ylabel('ECG, мВ')\n"
    "for _, row in states.iterrows():\n"
    "    for ax in axes:\n"
    "        ax.axvspan(row['start_s'], row['end_s'], color=colors[row['state']], alpha=.12, lw=0)\n"
    "for ax in axes: ax.set_xlim(0, t[-1])\n"
    "axes[2].set_xlabel('Время, с')\n"
    "axes[0].set_title('Обзор: сигналы и размеченные дыхательные состояния')\n"
    "fig.tight_layout(); plt.show()"
))

cells.append(nbf.v4.new_markdown_cell("## 3. Проверка R-зубцов"))
cells.append(nbf.v4.new_code_cell(
    "a, b = 600.0, 620.0\n"
    "m = (t >= a) & (t <= b)\n"
    "pm = (peaks['time_s'] >= a) & (peaks['time_s'] <= b)\n"
    "fig, ax = plt.subplots(figsize=(15, 4))\n"
    "ax.plot(t[m], ecg[m]*1000, lw=1, color='tab:green')\n"
    "ax.plot(peaks.loc[pm, 'time_s'], ecg[peaks.loc[pm, 'sample_index'].astype(int)]*1000, 'rv', ms=6)\n"
    "ax.set_xlabel('Время, с'); ax.set_ylabel('ECG, мВ'); ax.set_title('R-зубцы, 600–620 с')\n"
    "plt.tight_layout(); plt.show()"
))

cells.append(nbf.v4.new_markdown_cell("## 4. Ударный объём и дыхательные состояния"))
cells.append(nbf.v4.new_code_cell(
    "fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))\n"
    "q = cycles[cycles['quality']]\n"
    "for state in ['normal','hold_inhale','hold_exhale']:\n"
    "    sub = q[q['state'] == state]\n"
    "    axes[0].plot(sub['t_r_s'], sub['sv1_ml'], '.', ms=2, alpha=.5, color=colors[state], label=labels[state])\n"
    "    axes[1].hist(sub['sv1_ml'], bins=35, alpha=.4, color=colors[state], label=labels[state], density=True)\n"
    "axes[0].set_xlabel('Время, с'); axes[0].set_ylabel('SV1, мл'); axes[0].legend()\n"
    "axes[1].set_xlabel('SV1, мл'); axes[1].set_ylabel('Плотность'); axes[1].legend()\n"
    "axes[0].set_title('SV1 во времени'); axes[1].set_title('Распределение SV1 по состояниям')\n"
    "fig.tight_layout(); plt.show()\n"
    "tests[['endpoint','test','n_blocks','p_value','p_holm_endpoints']].round(5)"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 5. Ограничения\n\n"
    "- Одна запись одного испытуемого; циклы зависимы.\n"
    "- L не измерено; абсолютные мл — сценарий при L=25 см. Используйте SV/L².\n"
    "- ρ=135 Ом·см принято, не измерено.\n"
    "- Задержек после выдоха мало (3 интервала, 29 качественных циклов).\n"
    "- Первый маневр после вдоха не показал снижения SV; ответ неоднороден.\n"
    "- Амплитудный метод не является клинически валидированным.\n"
))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("Записан", OUT)
