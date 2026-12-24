"""Проверка ядра конвейера до визуализации."""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, resolve_paths, ensure_output_dirs
from src.data_loader import read_raw_csv, check_sampling, save_passport, data_passport, channel_summary
from src.signal_processing import filter_signals, save_filtered_signals, detect_breath_hold_candidates
from src.ecg_segmentation import detect_r_peaks, save_peaks
from src.kubicek_method import compute_kubicek_cycles, sensitivity_table
from src.alternative_method import comparison_statistics, comparison_table
from src.respiration_analysis import classify_hold_candidates, assign_states, state_intervals_table, state_statistics, block_means, maneuver_table
from src.statistics import compare_states, friedman_sensitivity, cycle_level_sensitivity, paired_maneuver_tests, correlation_analysis

t0=time.time()
cfg=resolve_paths(load_config()); ensure_output_dirs(cfg)
print("input", cfg["_input_path"])
data=read_raw_csv(cfg["_input_path"]); check_sampling(data, cfg["sampling"]["expected_fs_hz"], cfg["sampling"]["fs_tolerance_hz"])
print("data", data.n_rows, data.fs_hz, data.duration_s, data.column_map)
print(channel_summary(data).to_string(index=False))
filt=filter_signals(data,cfg)
print("filtered", filt.n_samples, filt.duration_s)
save_filtered_signals(filt, Path(cfg["_processed_path"])/"filtered_signals.npz")
peaks=detect_r_peaks(filt.ecg_detection_v, filt.fs_hz, cfg)
print("peaks", len(peaks), peaks.diagnostics)
save_peaks(peaks, cfg["_tables_path"])
kb=compute_kubicek_cycles(filt.rheo_filtered_mohm, filt.base_filtered_ohm, peaks, filt.fs_hz, cfg)
print("kubicek", kb.summary)
print(kb.cycles[["hr_bpm","z0_ohm","te_s","dzdt_max_ohm_s","sv1_ml","sv2_ml"]].describe().T.to_string())
print("quality", kb.cycles.quality.sum(), "of", len(kb.cycles))
print("reasons", kb.cycles["exclusion_reason"].value_counts().head(15).to_string())
print("comparison", comparison_statistics(kb.cycles))
cyc=kb.cycles.copy()
cand=detect_breath_hold_candidates(filt.resp_amp_time_s, filt.resp_amp_mohm,
    cfg["respiration"]["auto_hold_threshold_mohm"], cfg["respiration"]["auto_hold_min_duration_s"])
print("candidates", len(cand))
cand_df=classify_hold_candidates(cand, data.time_s, filt.base_filtered_ohm)
print(cand_df[["start_s","end_s","duration_s","mean_amplitude_mohm","base_delta_ohm","suggested_type"]].to_string(index=False))
cyc=assign_states(cyc, cfg["respiration"]["states"], cfg["respiration"]["guard_s"])
print(cyc.state.value_counts().to_string())
labels=cfg["respiration"]["state_labels"]
stats=state_statistics(cyc, cfg["respiration"]["states"], labels)
print(stats[["state","n_quality","duration_s","hr_mean","hr_sd","sv1_mean","sv1_sd","sv1_median","sv1_min","sv1_max"]].to_string(index=False))
blocks=block_means(cyc, cfg["respiration"]["block_s"], cfg["respiration"]["min_cycles_per_block"])
print("blocks", blocks.groupby("state").size().to_string())
main,pairs,diag=compare_states(blocks, labels)
print(main.to_string(index=False))
print("pairs\n",pairs.to_string(index=False))
man=maneuver_table(cyc, cfg["respiration"]["states"], labels)
print(man.to_string(index=False))
print("paired\n", paired_maneuver_tests(man).to_string(index=False))
print("elapsed", time.time()-t0)
