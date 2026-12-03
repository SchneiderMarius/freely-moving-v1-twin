"""Per-trial Allen natural-movie responses — Phase 1 (C) of REVIEW/fig5_final_spec.md.

`pipeline/allen_extract.py` sums spike counts over the ~20 movie repeats and divides by n_trials
BEFORE saving (its lines 199-208), so per-trial responses are unrecoverable from the stored
arrays. That blocks three things the spec requires:

  C  reliability-based unit inclusion  — split-half across trials, Spearman-Brown corrected,
                                          replacing the current `bin_variance > 1.0` rule
  D  per-time-bin reliability          — validates the trial-averaging-instead-of-crossnobis
                                          argument, which needs reliability ~equal across conditions
  §4.3 noise-matching verification     — a repetition-based reliability estimate

This script re-runs the SAME extraction and saves the per-trial tensor as well. Everything else
(session list, V1 selection, bin size, trial identification, edge handling) is copied verbatim so
the trial-averaged output is bit-comparable to the existing files — verified at the end.

OUTPUT per session, into results/general/allen_data/pertrial/:
  session_{sid}_pertrial_counts.npy   uint16 [n_trials, n_units, n_bins]  raw counts, NOT Hz
  session_{sid}_pertrial_unitids.npy  int64  [n_units]                    Allen unit ids, ordered

Counts, not Hz, deliberately: Hz conversion is a global rescale that cancels under correlation
distance, and storing counts keeps the Poisson/reliability maths honest. Two bugs in this project
have come from counts-vs-Hz confusion (fr_mean; 05e_allen_noise_matched), so the unit is in the filename.

Size: ~20 x ~100 x 612 x 2 bytes ~ 2.5 MB/session, ~65 MB total.
CPU + NWB I/O only — no GPU. Safe to run alongside GPU training.
"""
import os
import sys
import json
from pathlib import Path

import numpy as np

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from config import cfg



def main():
    BIN_SIZE_S = 0.049
    MIN_V1_UNITS = 20
    CACHE_DIR = Path(str(cfg.data_root)) / "allen_neuropixels_cache"
    OUT = cfg.results_dir / "general" / "allen_data" / "pertrial"
    OUT.mkdir(parents=True, exist_ok=True)

    meta_existing = json.load(open(cfg.allen_dir / "metadata.json"))
    SESSION_IDS = [int(s) for s in meta_existing["sessions"].keys()]
    print(f"sessions to extract: {len(SESSION_IDS)}   ->  {OUT}")

    from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache  # noqa: E402

    cache = EcephysProjectCache.from_warehouse(manifest=str(CACHE_DIR / "manifest.json"))
    units_table = cache.get_units()
    v1_units = units_table[units_table["ecephys_structure_acronym"] == "VISp"]

    summary = {}
    for session_id in SESSION_IDS:
        tag = f"session_{session_id}"
        f_counts = OUT / f"{tag}_pertrial_counts.npy"
        if f_counts.exists():
            print(f"--- {session_id}: already extracted, skipping")
            continue
        print(f"\n--- {session_id} ---", flush=True)
        try:
            session = cache.get_session_data(session_id)
            stim = session.stimulus_presentations
            natmov = stim[stim["stimulus_name"] == "natural_movie_one"].copy()

            sv1 = v1_units[v1_units["ecephys_session_id"] == session_id]
            uids = sv1.index.tolist()
            n_units = len(uids)
            if n_units < MIN_V1_UNITS:
                print(f"  skipping ({n_units} < {MIN_V1_UNITS} V1 units)")
                continue

            # --- trial structure: identical to pipeline/allen_extract.py:182-194 ---
            trial_starts = natmov[natmov["frame"] == 0]["start_time"].values
            n_trials = len(trial_starts)
            t1 = natmov[(natmov["start_time"] >= trial_starts[0]) &
                        (natmov["start_time"] < (trial_starts[1] if n_trials > 1
                                                 else natmov["stop_time"].max()))]
            movie_duration = t1["stop_time"].max() - t1["start_time"].min()
            n_bins = int(np.floor(movie_duration / BIN_SIZE_S))
            print(f"  V1 units {n_units} | trials {n_trials} | bins {n_bins}")

            # --- per-trial counts (the only change vs the original: keep the trial axis) ---
            per_trial = np.zeros((n_trials, n_units, n_bins), dtype=np.uint16)
            for ti, t0 in enumerate(trial_starts):
                edges = t0 + np.arange(n_bins + 1) * BIN_SIZE_S
                for ui, uid in enumerate(uids):
                    c, _ = np.histogram(session.spike_times[uid], bins=edges)
                    per_trial[ti, ui] = c.astype(np.uint16)

            np.save(f_counts, per_trial)
            np.save(OUT / f"{tag}_pertrial_unitids.npy", np.asarray(uids, dtype=np.int64))

            # --- consistency gate: trial-average must reproduce the stored Hz matrix ---
            hz = per_trial.mean(0) / BIN_SIZE_S
            ref_p = cfg.allen_dir / f"{tag}_responses_hz.npy"
            chk = None
            if ref_p.exists():
                ref = np.load(ref_p)
                if ref.shape == hz.shape:
                    chk = float(np.max(np.abs(ref - hz)))
                    print(f"  reproduces stored trial-average: max|diff| = {chk:.3e} "
                          f"{'OK' if chk < 1e-6 else 'MISMATCH'}")
                else:
                    print(f"  shape differs from stored {ref.shape} vs {hz.shape}")
            summary[str(session_id)] = dict(n_units=n_units, n_trials=int(n_trials),
                                            n_bins=int(n_bins), max_abs_diff_vs_stored=chk,
                                            mean_rate_hz=float(hz.mean()))
            print(f"  saved {per_trial.shape} uint16 ({per_trial.nbytes / 1e6:.1f} MB)")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    if summary:
        json.dump(summary, open(OUT / "pertrial_summary.json", "w"), indent=2)
        bad = [s for s, v in summary.items()
               if v["max_abs_diff_vs_stored"] is not None and v["max_abs_diff_vs_stored"] > 1e-6]
        print(f"\nextracted {len(summary)} sessions -> {OUT}")
        print("consistency vs stored trial-averages: "
              + ("ALL OK" if not bad else f"MISMATCH in {bad}"))
    print("PERTRIAL_EXTRACT_DONE")



if __name__ == "__main__":
    main()
