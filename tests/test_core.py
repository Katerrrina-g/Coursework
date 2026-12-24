"""Модульные тесты основных расчётов.

Запуск:
    python tests/test_core.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.ecg_segmentation import detect_r_peaks
from src.kubicek_method import amplitude_sv, kubicek_sv
from src.respiration_analysis import assign_states
from src.signal_processing import (
    butter_sos,
    detect_breath_hold_candidates,
    zero_phase_filter,
)
from src.statistics import cliffs_delta, holm_correction


class TestKubicek(unittest.TestCase):
    def test_dimensions_and_value(self) -> None:
        # 135 * 625 / 625 * 1.0 * 0.3 = 40.5 мл
        self.assertAlmostEqual(kubicek_sv(135.0, 25.0, 25.0, 1.0, 0.3), 40.5, places=9)

    def test_l2_scaling(self) -> None:
        a = kubicek_sv(135.0, 20.0, 20.0, 0.8, 0.25)
        b = kubicek_sv(135.0, 40.0, 20.0, 0.8, 0.25)
        self.assertAlmostEqual(b / a, 4.0, places=9)

    def test_invalid_z0(self) -> None:
        self.assertTrue(np.isnan(kubicek_sv(135.0, 25.0, 0.0, 1.0, 0.3)))

    def test_amplitude_method(self) -> None:
        # 135 * 625 / 400 * 0.1 = 21.09375
        self.assertAlmostEqual(amplitude_sv(135.0, 25.0, 20.0, 0.1), 21.09375, places=9)


class TestFilters(unittest.TestCase):
    def test_filter_length_and_finiteness(self) -> None:
        fs = 200.0
        t = np.arange(0, 10, 1 / fs)
        x = np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.default_rng(0).normal(size=len(t))
        sos = butter_sos(fs, (0.5, 40.0), "bandpass", 3)
        y = zero_phase_filter(x, sos)
        self.assertEqual(len(y), len(x))
        self.assertTrue(np.all(np.isfinite(y)))

    def test_highpass_rejects_slow(self) -> None:
        fs = 200.0
        t = np.arange(0, 30, 1 / fs)
        slow = np.sin(2 * np.pi * 0.2 * t)
        sos = butter_sos(fs, 0.55, "highpass", 3)
        y = zero_phase_filter(slow, sos)
        k = int(fs * 5)
        self.assertLess(np.std(y[k:-k]), 0.2 * np.std(slow))

    def test_invalid_cutoff(self) -> None:
        with self.assertRaises(ValueError):
            butter_sos(200.0, 150.0, "lowpass", 3)


class TestRDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_config()
        cls.cfg = cfg
        cls.fs = 200.0
        cls.t = np.arange(0, 20, 1 / cls.fs)
        rng = np.random.default_rng(7)
        x = np.full_like(cls.t, 0.02)
        cls.r_times = np.arange(0.7, 19.5, 1.0)
        for rt in cls.r_times:
            x += 0.22 * np.exp(-0.5 * ((cls.t - rt) / 0.012) ** 2)
        x += 0.03 * np.sin(2 * np.pi * 0.3 * cls.t)
        x += rng.normal(0, 0.003, size=len(cls.t))
        sos = butter_sos(cls.fs, (8.0, 30.0), "bandpass", 3)
        cls.det = zero_phase_filter(x, sos)

    def test_detects_expected_r_peaks(self) -> None:
        peaks = detect_r_peaks(self.det, self.fs, self.cfg)
        self.assertLessEqual(abs(len(peaks) - len(self.r_times)), 1)
        # Каждый ожидаемый пик должен иметь обнаруженный в пределах 40 мс
        detected = peaks.times_s
        for rt in self.r_times:
            self.assertLess(np.min(np.abs(detected - rt)), 0.04)
        self.assertGreater(peaks.diagnostics["median_template_corr"], 0.8)

    def test_rr_is_close_to_one_second(self) -> None:
        peaks = detect_r_peaks(self.det, self.fs, self.cfg)
        rr = np.diff(peaks.times_s)
        self.assertAlmostEqual(float(np.median(rr)), 1.0, delta=0.02)


class TestStates(unittest.TestCase):
    def test_assign_states_guard(self) -> None:
        cycles = pd.DataFrame(
            {
                "t_r_s": [9.5, 11.0, 19.0, 21.0],
                "t_next_s": [10.5, 12.0, 20.0, 22.0],
            }
        )
        out = assign_states(cycles, {"hold_inhale": [[10.0, 20.0]]}, guard_s=1.0)
        # Внутри [11, 19] полностью помещается только цикл 11.0–12.0
        self.assertEqual(out["state"].tolist(), ["other", "hold_inhale", "other", "other"])

    def test_hold_candidates(self) -> None:
        t = np.arange(0, 40, 0.25)
        amp = np.full_like(t, 50.0)
        amp[(t >= 12) & (t <= 22)] = 2.0
        segs = detect_breath_hold_candidates(t, amp, threshold_mohm=15, min_duration_s=5)
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(segs[0]["start_s"], 12.0, delta=0.3)
        self.assertAlmostEqual(segs[0]["end_s"], 22.0, delta=0.3)


class TestStatisticsHelpers(unittest.TestCase):
    def test_holm(self) -> None:
        p = np.array([0.01, 0.02, 0.03])
        out = holm_correction(p)
        np.testing.assert_allclose(out, [0.03, 0.04, 0.04], atol=1e-12)

    def test_cliffs_delta(self) -> None:
        x = np.array([10, 11, 12])
        y = np.array([1, 2, 3])
        self.assertAlmostEqual(cliffs_delta(x, y), 1.0)
        self.assertAlmostEqual(cliffs_delta(y, x), -1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
