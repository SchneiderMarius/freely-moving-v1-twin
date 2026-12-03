"""
Allen Visual Coding - Data Extraction Pipeline
================================================
Extracts natural_movie_one stimulus frames and trial-averaged
V1 responses from Neuropixels sessions. Saves everything as
numpy files for use in the digital twin model environment.

Run in the allen_env conda environment.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

# ============================================================
# CONFIG — paths via config.py
# ============================================================
import sys, os
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))


def main():
    try:
        from config import cfg
        CACHE_DIR = Path(str(cfg.data_root)) / "allen_neuropixels_cache"
        OUTPUT_DIR = cfg.allen_dir
    except ImportError:
        CACHE_DIR = Path("./allen_neuropixels_cache")
        OUTPUT_DIR = Path("./results/general/allen_data")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    BIN_SIZE_S = 0.049  # 49ms bins to match digital twin model (~48ms)
    MIN_V1_UNITS = 30   # minimum V1 units per session

    # Sessions selected for having high V1 unit counts
    SESSION_IDS = [715093703, 719161530, 721123822, 732592105, 737581020]

    # ============================================================
    # STEP 1: Get natural_movie_one frames via ophys API
    # ============================================================
    # The Neuropixels EcephysSession doesn't have stimulus_templates,
    # but the two-photon BrainObservatoryCache does. It's the same
    # movie stimulus used in both datasets.

    print("=" * 60)
    print("STEP 1: Extracting natural_movie_one stimulus frames")
    print("=" * 60)

    try:
        from allensdk.core.brain_observatory_cache import BrainObservatoryCache

        ophys_cache_dir = CACHE_DIR / "ophys"
        ophys_cache_dir.mkdir(exist_ok=True)
        ophys_manifest = ophys_cache_dir / "manifest.json"

        boc = BrainObservatoryCache(manifest_file=str(ophys_manifest))

        # This downloads the natural movie template (~small file)
        movie_frames = boc.get_natural_movie_template(number=1)

        print(f"Movie frames shape: {movie_frames.shape}")
        print(f"dtype: {movie_frames.dtype}")
        print(f"Value range: [{movie_frames.min()}, {movie_frames.max()}]")

        # Expected: (900, height, width) - 900 frames of grayscale movie
        # or possibly (900, height, width, channels)
        if movie_frames.ndim == 3:
            n_frames, height, width = movie_frames.shape
            print(f"Grayscale movie: {n_frames} frames, {height}x{width} pixels")
        elif movie_frames.ndim == 4:
            n_frames, height, width, channels = movie_frames.shape
            print(f"Movie: {n_frames} frames, {height}x{width} pixels, {channels} channels")
        else:
            print(f"Unexpected dimensionality: {movie_frames.ndim}")

        # Save movie frames
        np.save(OUTPUT_DIR / "natural_movie_one_frames.npy", movie_frames)
        print(f"Saved movie frames to {OUTPUT_DIR / 'natural_movie_one_frames.npy'}")

        # Save a few sample frames as images for visual inspection
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 5, figsize=(20, 4))
            sample_indices = [0, 180, 360, 540, 720]  # evenly spaced through movie
            for ax, idx in zip(axes, sample_indices):
                if movie_frames.ndim == 3:
                    ax.imshow(movie_frames[idx], cmap='gray')
                else:
                    ax.imshow(movie_frames[idx])
                ax.set_title(f"Frame {idx}")
                ax.axis('off')
            plt.suptitle("natural_movie_one sample frames")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "sample_movie_frames.png", dpi=150)
            plt.close()
            print(f"Saved sample frames visualization")
        except Exception as e:
            print(f"Could not save visualization: {e}")

    except Exception as e:
        print(f"ERROR loading movie via ophys API: {e}")
        print("\nAlternative: try loading directly from NWB file...")
        print("We'll attempt this below if the ophys route fails.")

        # Fallback: try to extract from the NWB file of one of our sessions
        # The stimulus frames might be embedded in the NWB file even if
        # the SDK wrapper doesn't expose them
        try:
            import h5py

            # Find an NWB file from our downloaded sessions
            nwb_files = list(CACHE_DIR.glob("session_*/session_*.nwb")) + \
                        list(CACHE_DIR.glob("session_*.nwb")) + \
                        list(CACHE_DIR.glob("**/*.nwb"))

            if nwb_files:
                print(f"\nFound NWB files: {[str(f) for f in nwb_files[:3]]}")
                with h5py.File(nwb_files[0], 'r') as f:
                    print("\nNWB file top-level keys:")
                    for key in f.keys():
                        print(f"  {key}")
                    if 'stimulus' in f:
                        print("\nStimulus group contents:")
                        def print_h5_tree(group, prefix="  "):
                            for key in group.keys():
                                item = group[key]
                                if isinstance(item, h5py.Group):
                                    print(f"{prefix}{key}/")
                                    if len(prefix) < 12:  # limit depth
                                        print_h5_tree(item, prefix + "  ")
                                else:
                                    print(f"{prefix}{key}: {item.shape if hasattr(item, 'shape') else '(scalar)'}")
                        print_h5_tree(f['stimulus'])
            else:
                print("No NWB files found in cache directory")
                print(f"Cache dir contents: {list(CACHE_DIR.iterdir())}")
        except Exception as e2:
            print(f"Fallback also failed: {e2}")

    # ============================================================
    # STEP 2: Extract trial-averaged responses for all sessions
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 2: Extracting trial-averaged responses")
    print("=" * 60)

    from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache

    manifest_path = CACHE_DIR / "manifest.json"
    cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

    # Get units table for V1 filtering
    units_table = cache.get_units()
    v1_units = units_table[units_table["ecephys_structure_acronym"] == "VISp"]

    # Metadata to save alongside responses
    all_session_metadata = {}

    for session_id in SESSION_IDS:
        print(f"\n--- Session {session_id} ---")

        try:
            session = cache.get_session_data(session_id)
            stim_table = session.stimulus_presentations
            natmov = stim_table[stim_table["stimulus_name"] == "natural_movie_one"].copy()

            # Get V1 unit IDs for this session
            session_v1_units = v1_units[v1_units["ecephys_session_id"] == session_id]
            v1_unit_ids = session_v1_units.index.tolist()
            n_units = len(v1_unit_ids)
            print(f"  V1 units: {n_units}")

            if n_units < MIN_V1_UNITS:
                print(f"  Skipping (below minimum of {MIN_V1_UNITS})")
                continue

            # Identify trial structure
            trial_starts = natmov[natmov["frame"] == 0]["start_time"].values
            n_trials = len(trial_starts)
            print(f"  Trials (repeats): {n_trials}")

            # Movie duration from first trial
            trial1_frames = natmov[
                (natmov["start_time"] >= trial_starts[0]) &
                (natmov["start_time"] < (trial_starts[1] if n_trials > 1 else natmov["stop_time"].max()))
            ]
            movie_duration = trial1_frames["stop_time"].max() - trial1_frames["start_time"].min()
            n_bins = int(np.floor(movie_duration / BIN_SIZE_S))
            print(f"  Movie duration: {movie_duration:.2f} s")
            print(f"  Time bins ({BIN_SIZE_S*1000:.0f}ms): {n_bins}")

            # Build trial-averaged response matrix
            response_matrix = np.zeros((n_units, n_bins))

            for trial_idx, t_start in enumerate(trial_starts):
                bin_edges = t_start + np.arange(n_bins + 1) * BIN_SIZE_S
                for unit_idx, uid in enumerate(v1_unit_ids):
                    spike_times = session.spike_times[uid]
                    counts, _ = np.histogram(spike_times, bins=bin_edges)
                    response_matrix[unit_idx] += counts

            # Average over trials, convert to firing rate
            response_matrix /= n_trials
            response_matrix_hz = response_matrix / BIN_SIZE_S

            # Quality metrics
            bin_variance = response_matrix_hz.var(axis=1)
            responsive_mask = bin_variance > 1.0
            n_responsive = responsive_mask.sum()
            frac_zero = (response_matrix == 0).mean()

            print(f"  Response matrix: {response_matrix_hz.shape}")
            print(f"  Mean rate: {response_matrix_hz.mean():.2f} Hz")
            print(f"  Responsive units: {n_responsive}/{n_units}")
            print(f"  Zero bin fraction: {frac_zero:.3f}")

            # Save response matrix (all units and responsive-only)
            np.save(
                OUTPUT_DIR / f"session_{session_id}_responses_hz.npy",
                response_matrix_hz
            )
            np.save(
                OUTPUT_DIR / f"session_{session_id}_responses_hz_responsive.npy",
                response_matrix_hz[responsive_mask]
            )

            # Save unit metadata
            unit_meta = session_v1_units[["probe_vertical_position",
                                           "probe_horizontal_position",
                                           "firing_rate", "snr",
                                           "d_prime", "isi_violations"]].copy()
            unit_meta["responsive"] = responsive_mask
            unit_meta.to_csv(OUTPUT_DIR / f"session_{session_id}_unit_metadata.csv")

            # Collect session-level metadata
            all_session_metadata[str(session_id)] = {
                "n_v1_units": n_units,
                "n_responsive_units": int(n_responsive),
                "n_trials": n_trials,
                "n_time_bins": n_bins,
                "bin_size_s": BIN_SIZE_S,
                "movie_duration_s": float(movie_duration),
                "mean_rate_hz": float(response_matrix_hz.mean()),
                "frac_zero_bins": float(frac_zero),
                "v1_unit_ids": v1_unit_ids,
            }

            print(f"  Saved to {OUTPUT_DIR}")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # ============================================================
    # STEP 3: Build frame-to-bin mapping for 5-frame input clips
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 3: Building 5-frame input clips on 49ms grid")
    print("=" * 60)

    # Your model takes 5 frames at 49ms intervals as input.
    # Allen movie is at 30fps (~33.3ms per frame).
    # For each 49ms time bin, we need the 5 most recent frames
    # at t, t-49ms, t-98ms, t-147ms, t-196ms.

    # Movie frame times (30fps)
    frame_duration_s = 1.0 / 30.0  # ~33.3ms
    n_movie_frames = 900
    movie_frame_times = np.arange(n_movie_frames) * frame_duration_s  # onset time of each frame

    # Model time bins (49ms)
    n_bins = int(np.floor(n_movie_frames * frame_duration_s / BIN_SIZE_S))
    bin_centers = (np.arange(n_bins) + 0.5) * BIN_SIZE_S  # center of each bin

    # For each bin, find the 5 input frame indices
    # The model expects frames at: t, t-49ms, t-98ms, t-147ms, t-196ms
    # where t is the center (or end) of the current bin.
    # Using bin center as reference time:

    input_offsets_s = np.array([0, -0.049, -0.098, -0.147, -0.196])
    clip_indices = np.zeros((n_bins, 5), dtype=int)

    for bin_idx in range(n_bins):
        t_ref = bin_centers[bin_idx]
        for offset_idx, offset in enumerate(input_offsets_s):
            t_frame = t_ref + offset
            # Find nearest movie frame
            frame_idx = np.argmin(np.abs(movie_frame_times - t_frame))
            # Clamp to valid range
            frame_idx = np.clip(frame_idx, 0, n_movie_frames - 1)
            clip_indices[bin_idx, offset_idx] = frame_idx

    print(f"Clip indices shape: {clip_indices.shape}")
    print(f"  (n_time_bins x 5_input_frames)")
    print(f"First 5 clips:")
    for i in range(5):
        print(f"  Bin {i} (t={bin_centers[i]*1000:.1f}ms): frames {clip_indices[i]}")
    print(f"Last 5 clips:")
    for i in range(n_bins-5, n_bins):
        print(f"  Bin {i} (t={bin_centers[i]*1000:.1f}ms): frames {clip_indices[i]}")

    # Check: how many unique frame indices are actually used?
    unique_frames_used = np.unique(clip_indices)
    print(f"\nUnique movie frames used: {len(unique_frames_used)} / {n_movie_frames}")

    # Check: first few bins will have clamped (repeated) early frames
    n_clamped_bins = np.sum(clip_indices[:, -1] == 0)
    print(f"Bins where earliest input frame is clamped to frame 0: {n_clamped_bins}")
    print("(These edge bins may need to be excluded from RSA)")

    # Save clip indices
    np.save(OUTPUT_DIR / "clip_frame_indices.npy", clip_indices)
    np.save(OUTPUT_DIR / "bin_centers_s.npy", bin_centers)

    # ============================================================
    # STEP 4: Save metadata
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 4: Saving metadata")
    print("=" * 60)

    metadata = {
        "bin_size_s": BIN_SIZE_S,
        "n_time_bins": n_bins,
        "n_movie_frames": n_movie_frames,
        "movie_fps": 30,
        "movie_duration_s": float(n_movie_frames * frame_duration_s),
        "model_input_frames": 5,
        "input_offsets_s": input_offsets_s.tolist(),
        "sessions": all_session_metadata,
    }

    with open(OUTPUT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"Metadata saved to {OUTPUT_DIR / 'metadata.json'}")

    # ============================================================
    # STEP 5: Summary
    # ============================================================
    print(f"\n{'=' * 60}")
    print("EXTRACTION SUMMARY")
    print("=" * 60)

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Files created:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        size_mb = f.stat().st_size / 1e6
        print(f"  {f.name}: {size_mb:.2f} MB")

    print(f"\nSession summary:")
    for sid, meta in all_session_metadata.items():
        print(f"  Session {sid}: {meta['n_responsive_units']}/{meta['n_v1_units']} "
              f"responsive V1 units, {meta['n_time_bins']} bins, "
              f"mean rate {meta['mean_rate_hz']:.1f} Hz")

    print(f"\nNext steps (in digital twin model environment):")
    print(f"1. Load natural_movie_one_frames.npy")
    print(f"2. Load clip_frame_indices.npy to build 5-frame input clips")
    print(f"3. Preprocess frames to match model input format")
    print(f"4. Run model forward pass -> predicted responses")
    print(f"5. Load session_*_responses_hz.npy for Allen neural data")
    print(f"6. Compute RDMs and RSA")



if __name__ == "__main__":
    main()
