"""
preprocess.py  —  Pipeline 1: Raw H5 → segmented numpy arrays
==============================================================
Faithfully reproduces the preprocessing in 0_preprocess_data.ipynb.

Changes vs. original notebook
------------------------------
- del_index trimming REMOVED (per explicit decision — all frames used as recorded)
- All other operations are IDENTICAL to the notebook:
    spikes:   chunk_sum   (SUM of 3 bins, preserves spike count)
    video:    chunk_mean  (MEAN of 3 bins) + middle frame variant
    behavior: chunk_mean  (MEAN of 3 bins)
    bad_units from dt025 file, same exclusion logic
    70/30 train/test, chronological, within each segment
- behavior_stats.npz computed on raw 16ms signal (session-wide distribution)
- behavior_diff_stats.npz computed on chunked 48ms signal (matches dataloader)

NOTE on del_index: The original notebook trimmed 070921_J553RT at frame 161469
to remove an inactive tail. We now keep all frames. This slightly increases the
stationary fraction for that session. If you want to restore the trim, set:
    DEL_INDEX = {"070921_J553RT": 161469}

Raw data format (dt016 H5, 16ms bins)
--------------------------------------
  model_vid_sm        [T, 60, 80]  head-cam video
  model_vid_sm_shift  [T, 60, 80]  eye-position-shifted video
  model_nsp           [T, N]       spike counts (16ms bins)
  model_speed         [T]          body speed (cm/s)
  model_gz            [T]          head yaw velocity (rad/s)
  model_pitch         [T]          head pitch (rad)
  model_roll          [T]          head roll (rad)
  model_phi           [T]          vertical eye position (rad)
  model_th            [T]          horizontal eye position (rad)
  model_eyerad        [T]          pupil radius (pixels)
bad_units from dt025 file (integer array of excluded unit indices)

Output structure per session
-----------------------------
mouse-data-{segment_num}-segment-split-70-30-48ms/{file_id}/
  train_nsp_seg_{i}.npy          [T_train, N_good]
  test_nsp_seg_{i}.npy           [T_test,  N_good]
  train_vid_mean_seg_{i}.npy     [T_train, 60, 80]
  test_vid_mean_seg_{i}.npy
  train_vid_middle_seg_{i}.npy   [T_train, 60, 80]
  test_vid_middle_seg_{i}.npy
  train_vid_shift_mean_seg_{i}.npy
  test_vid_shift_mean_seg_{i}.npy
  train_vid_shift_middle_seg_{i}.npy
  test_vid_shift_middle_seg_{i}.npy
  train_{speed,gz,pitch,roll,phi,th,eyerad}_seg_{i}.npy  [T_train]
  test_{speed,gz,pitch,roll,phi,th,eyerad}_seg_{i}.npy   [T_test]
  behavior_stats.npz             {key: {mean,std,min,max}}  (raw 16ms)
  behavior_diff_stats.npz        {key_diff: {mean,std,min,max}} (48ms diffs)
"""

import sys, os
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))

import os
import h5py
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURE — all paths via config.py
# ============================================================
from config import cfg

FILE_IDS     = cfg.FILE_IDS
TRAIN_RATIO  = cfg.TRAIN_RATIO
SEGMENT_NUMS = cfg.SEGMENT_NUMS
CHUNK        = cfg.CHUNK

# Set to {} to use ALL frames (current default).
# To restore original trim: DEL_INDEX = {"070921_J553RT": 161469}
DEL_INDEX = {}
# ============================================================


# ---- H5 loader (identical to notebook) ----------------------

def _recursive_load(h5file, path, fields=None):
    out = {}
    for key, item in h5file[path].items():
        if fields is not None and key not in fields:
            continue
        if isinstance(item, h5py._hl.dataset.Dataset):
            out[key] = item[()]
        elif isinstance(item, h5py._hl.group.Group):
            out[key] = _recursive_load(h5file, path + key + "/")
    return out

def load_h5(path, fields=None):
    with h5py.File(path, "r") as f:
        return _recursive_load(f, "/", fields=fields)


# ---- Aggregation helpers (identical to notebook) ------------

def chunk_sum_1d(arr, chunk=3):
    """SUM of chunk bins. Used for spikes."""
    n = arr.shape[0]
    return arr[: n // chunk * chunk].reshape(n // chunk, chunk).sum(axis=1)

def chunk_mean_1d(arr, chunk=3):
    """MEAN of chunk bins. Used for behavior."""
    n = arr.shape[0]
    return arr[: n // chunk * chunk].reshape(n // chunk, chunk).mean(axis=1)

def chunk_sum_3d(arr, chunk=3):
    """Sum pool for video: [T,H,W] -> [T//chunk, H, W]. Notebook divides by chunk after."""
    n = arr.shape[0]
    return arr[: n // chunk * chunk].reshape(n // chunk, chunk, arr.shape[1], arr.shape[2]).sum(axis=1)

def chunk_middle_3d(arr, chunk=3):
    """Middle frame of each chunk: [T,H,W] -> [T//chunk, H, W]."""
    n = arr.shape[0]
    total = n // chunk
    return np.stack([arr[i * chunk + chunk // 2] for i in range(total)])

def chunk_sum_nsp(arr, chunk=3):
    """SUM pool for spike matrix [T, N] -> [T//chunk, N]."""
    n = arr.shape[0]
    return arr[: n // chunk * chunk].reshape(n // chunk, chunk, arr.shape[1]).sum(axis=1)


# ---- Split and save helper (identical to notebook) ----------

def split_data(data_array, segment_idx, segment_start, segment_end,
               split_index, data_name, save_folder):
    train = data_array[segment_start:split_index]
    test  = data_array[split_index:segment_end]
    np.save(f"{save_folder}/train_{data_name}_seg_{segment_idx}.npy", train)
    np.save(f"{save_folder}/test_{data_name}_seg_{segment_idx}.npy",  test)
    return train.shape[0], test.shape[0]


# ---- Main preprocessing function ----------------------------

def split_data_for_file(file_id, train_ratio, segment_num,
                        del_index=None, chunk=3,
                        raw_dir=None, save_root=None):
    """
    Exact reproduction of split_data_for_file() from 0_preprocess_data.ipynb.
    del_index: if set, truncate raw data at this 16ms frame before chunking.
    """
    if raw_dir is None:
        raw_dir = str(cfg.gdrive_raw)
    if save_root is None:
        save_root = str(cfg.data_root)
    date = file_id.split("_")[0]
    old_h5 = f"{raw_dir}/{date}/{file_id}_ModelData_dt025_rawWorldCam_2ds.h5"
    new_h5 = f"{raw_dir}/{date}/ModelData_{file_id}_dt016_rawWorldCam_2ds.h5"
    save_folder = f"{save_root}/mouse-data-{segment_num}-segment-split-70-30-48ms/{file_id}"

    os.makedirs(save_folder, exist_ok=True)

    print(f"\n{'='*60}\nProcessing: {file_id}")
    print(f"  dt016: {new_h5}")
    print(f"  dt025: {old_h5}")
    print(f"  Output: {save_folder}")

    # Load
    bad_units = load_h5(old_h5, fields=["bad_units"])["bad_units"]
    h5_data   = load_h5(new_h5, fields=[
        "model_vid_sm", "model_vid_sm_shift", "model_nsp",
        "model_speed", "model_gz", "model_pitch", "model_roll",
        "model_phi", "model_th", "model_eyerad",
    ])

    # Total length after chunking (apply del_index if specified)
    if del_index is not None:
        total_len = del_index // chunk
        print(f"  Trimming at frame {del_index} → {total_len} 48ms frames")
    else:
        total_len = h5_data["model_vid_sm"].shape[0] // chunk
        print(f"  Using all frames → {total_len} 48ms frames")

    # Segment boundaries
    length_per_seg = total_len // segment_num
    start_idx = [i * length_per_seg for i in range(segment_num)]
    end_idx   = [(i + 1) * length_per_seg for i in range(segment_num)]
    split_idx = [int(s + (e - s) * train_ratio)
                 for s, e in zip(start_idx, end_idx)]

    print(f"  Segments: {segment_num} × ~{length_per_seg} frames "
          f"({train_ratio:.0%}/{1-train_ratio:.0%})")

    # --- Spikes: SUM, exclude bad units ---
    print("  Processing spikes...")
    neural_spikes_raw = []
    for unit_num in range(h5_data["model_nsp"].shape[1]):
        if unit_num not in set(bad_units.tolist()):
            neural_spikes_raw.append(
                chunk_sum_1d(h5_data["model_nsp"][:, unit_num], chunk)
            )
    neural_spikes = np.stack(neural_spikes_raw, axis=1)
    print(f"  Spikes: {h5_data['model_nsp'].shape[1]} raw → "
          f"{neural_spikes.shape[1]} good units, {neural_spikes.shape[0]} frames")

    # --- Video: MEAN (= sum/chunk as in notebook) and middle ---
    print("  Processing video...")
    vid_mean         = chunk_sum_3d(h5_data["model_vid_sm"],       chunk) / chunk
    vid_middle       = chunk_middle_3d(h5_data["model_vid_sm"],    chunk)
    vid_shift_mean   = chunk_sum_3d(h5_data["model_vid_sm_shift"], chunk) / chunk
    vid_shift_middle = chunk_middle_3d(h5_data["model_vid_sm_shift"], chunk)

    # --- Behavior: MEAN ---
    print("  Processing behavior...")
    speed  = chunk_mean_1d(h5_data["model_speed"], chunk)
    gz     = chunk_mean_1d(h5_data["model_gz"],    chunk)
    pitch  = chunk_mean_1d(h5_data["model_pitch"], chunk)
    roll   = chunk_mean_1d(h5_data["model_roll"],  chunk)
    phi    = chunk_mean_1d(h5_data["model_phi"],   chunk)
    th     = chunk_mean_1d(h5_data["model_th"],    chunk)
    eyerad = chunk_mean_1d(h5_data["model_eyerad"],chunk)

    # --- behavior_stats.npz: on RAW 16ms signal (session-wide distribution) ---
    print("  Computing behavior stats (raw 16ms signal)...")
    behav_keys_raw = {
        "speed":  h5_data["model_speed"],
        "gz":     h5_data["model_gz"],
        "pitch":  h5_data["model_pitch"],
        "roll":   h5_data["model_roll"],
        "phi":    h5_data["model_phi"],
        "th":     h5_data["model_th"],
        "eyerad": h5_data["model_eyerad"],
    }
    stats = {}
    for key, arr in behav_keys_raw.items():
        arr = np.nan_to_num(arr.astype(np.float32))
        stats[key] = {
            "mean": float(np.nanmean(arr)),
            "std":  float(np.nanstd(arr)),
            "min":  float(np.nanmin(arr)),
            "max":  float(np.nanmax(arr)),
        }
    np.savez(os.path.join(save_folder, "behavior_stats.npz"), **stats)

    # --- behavior_diff_stats.npz: on chunked 48ms signal ---
    # Matches how dataloader computes diffs at runtime (np.diff on 48ms arrays)
    diff_stats = {}
    for key, arr_48 in [("pitch", pitch), ("roll", roll),
                         ("phi", phi), ("th", th), ("eyerad", eyerad)]:
        diff = np.diff(arr_48, prepend=arr_48[0])
        diff_stats[f"{key}_diff"] = {
            "mean": float(np.nanmean(diff)),
            "std":  float(np.nanstd(diff)),
            "min":  float(np.nanmin(diff)),
            "max":  float(np.nanmax(diff)),
        }
    np.savez(os.path.join(save_folder, "behavior_diff_stats.npz"), **diff_stats)
    print(f"  Saved behavior_stats.npz + behavior_diff_stats.npz")

    # --- Save all segments ---
    print("  Saving segments...")
    arrays = {
        "nsp":             neural_spikes,
        "vid_mean":        vid_mean,
        "vid_middle":      vid_middle,
        "vid_shift_mean":  vid_shift_mean,
        "vid_shift_middle":vid_shift_middle,
        "speed":           speed,
        "gz":              gz,
        "pitch":           pitch,
        "roll":            roll,
        "phi":             phi,
        "th":              th,
        "eyerad":          eyerad,
    }
    for seg_i in range(segment_num):
        for name, arr in arrays.items():
            split_data(arr, seg_i, start_idx[seg_i], end_idx[seg_i],
                       split_idx[seg_i], name, save_folder)

    print(f"  DONE: {file_id}")
    return {
        "file_id": file_id, "n_units": neural_spikes.shape[1],
        "n_frames_48ms": total_len, "save_dir": save_folder,
    }


# ---- save_behavior_stats standalone (also in notebook) ------

def save_behavior_stats(file_id, train_ratio, segment_num,
                        del_index=None, chunk=3,
                        raw_dir=None, save_root=None):
    """
    Standalone stats-only version (same as notebook's save_behavior_stats).
    Useful to regenerate stats without re-splitting all data.
    """
    if raw_dir is None:
        raw_dir = str(cfg.gdrive_raw)
    if save_root is None:
        save_root = str(cfg.data_root)
    date = file_id.split("_")[0]
    old_h5 = f"{raw_dir}/{date}/{file_id}_ModelData_dt025_rawWorldCam_2ds.h5"
    new_h5 = f"{raw_dir}/{date}/ModelData_{file_id}_dt016_rawWorldCam_2ds.h5"
    save_folder = f"{save_root}/mouse-data-{segment_num}-segment-split-70-30-48ms/{file_id}"
    os.makedirs(save_folder, exist_ok=True)

    h5_data = load_h5(new_h5, fields=[
        "model_speed", "model_gz", "model_pitch", "model_roll",
        "model_phi", "model_th", "model_eyerad",
    ])

    stats = {}
    for key in ["speed", "gz", "pitch", "roll", "phi", "th", "eyerad"]:
        arr = np.nan_to_num(h5_data[f"model_{key}"].astype(np.float32))
        stats[key] = {
            "mean": float(np.nanmean(arr)),
            "std":  float(np.nanstd(arr)),
            "min":  float(np.nanmin(arr)),
            "max":  float(np.nanmax(arr)),
        }

    np.savez(os.path.join(save_folder, "behavior_stats.npz"), **stats)
    print(f"Saved behavior_stats.npz for {file_id}")
    return stats


# ---- Sanity check -------------------------------------------

def sanity_check(file_id, segment_num, save_root=None):
    if save_root is None:
        save_root = str(cfg.data_root)
    save_dir = f"{save_root}/mouse-data-{segment_num}-segment-split-70-30-48ms/{file_id}"
    expected = ["nsp", "vid_mean", "vid_middle", "vid_shift_mean",
                "vid_shift_middle", "speed", "gz", "pitch", "roll",
                "phi", "th", "eyerad"]
    ok = True
    n_units_set = set()

    for seg_i in range(segment_num):
        for split in ["train", "test"]:
            for var in expected:
                path = f"{save_dir}/{split}_{var}_seg_{seg_i}.npy"
                if not os.path.exists(path):
                    print(f"  MISSING: {path}"); ok = False
                elif var == "nsp" and split == "train":
                    arr = np.load(path, mmap_mode="r")
                    n_units_set.add(arr.shape[1])

    for fname in ["behavior_stats.npz", "behavior_diff_stats.npz"]:
        path = f"{save_dir}/{fname}"
        if not os.path.exists(path):
            print(f"  MISSING: {path}"); ok = False
        else:
            d = np.load(path, allow_pickle=True)
            print(f"  {fname}: {sorted(d.files)}")

    if len(n_units_set) > 1:
        print(f"  INCONSISTENT neuron counts: {n_units_set}"); ok = False
    elif n_units_set:
        print(f"  Neurons: {n_units_set.pop()} (consistent)")

    status = "OK" if ok else "FAILED"
    print(f"  [{status}] {file_id}, segment_num={segment_num}")
    return ok


# ---- Entry point --------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--file_ids",      nargs="+", default=FILE_IDS)
    p.add_argument("--segment_nums",  nargs="+", type=int, default=SEGMENT_NUMS)
    p.add_argument("--train_ratio",   type=float, default=TRAIN_RATIO)
    p.add_argument("--raw_dir",       default=str(cfg.gdrive_raw))
    p.add_argument("--save_root",     default=str(cfg.data_root))
    p.add_argument("--stats_only",    action="store_true",
                   help="Only regenerate behavior_stats.npz files")
    p.add_argument("--check_only",    action="store_true",
                   help="Only run sanity check on existing files")
    p.add_argument("--restore_trim",  action="store_true",
                   help="Restore del_index=161469 trim for 070921_J553RT")
    args = p.parse_args()

    del_index_map = {}
    if args.restore_trim:
        del_index_map = {"070921_J553RT": 161469}
        print("NOTE: Restoring del_index trim for 070921_J553RT")

    if args.check_only:
        for fid in args.file_ids:
            for seg_num in args.segment_nums:
                print(f"\nChecking {fid} (segment_num={seg_num})...")
                sanity_check(fid, seg_num, save_root=args.save_root)

    elif args.stats_only:
        for fid in args.file_ids:
            for seg_num in args.segment_nums:
                save_behavior_stats(
                    fid, args.train_ratio, seg_num,
                    raw_dir=args.raw_dir, save_root=args.save_root
                )
    else:
        results = []
        for seg_num in args.segment_nums:
            for fid in args.file_ids:
                r = split_data_for_file(
                    fid, args.train_ratio, seg_num,
                    del_index=del_index_map.get(fid),
                    raw_dir=args.raw_dir, save_root=args.save_root,
                )
                results.append(r)

        print("\n" + "="*60)
        print("DONE. Summary:")
        for r in results:
            print(f"  {r['file_id']}: {r['n_units']} units, "
                  f"{r['n_frames_48ms']} frames → {r['save_dir']}")

        print("\nSanity checks:")
        for r in results:
            sanity_check(r["file_id"], r["segment_num"] if "segment_num" in r
                         else args.segment_nums[0], save_root=args.save_root)
