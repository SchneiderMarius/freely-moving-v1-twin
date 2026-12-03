"""
preprocess_units.py  —  Pipeline 2: Cell-type and depth information
====================================================================
Extracts waveform, cortical depth, and E/I classification from the
dt025 H5 files for use in Figure 2 of the manuscript.

H5 fields used (from dt025 files)
-----------------------------------
  Wn_depth_from_layer5  [N]        cortical depth relative to layer 5 (µm, negative = above L5)
  exh_inh               [N]        excitatory/inhibitory label (1=exc, -1 or 0=inh)
  unit_nums             [N]        original unit indices (before bad_unit removal)
  bad_units             [N_bad]    indices of excluded units

Output per session
-------------------
  unit_info_{file_id}.npz:
    depth_from_l5       [N_good]   depth of good units (µm)
    exh_inh             [N_good]   E/I label of good units
    unit_nums_good      [N_good]   original unit indices kept
    unit_nums_bad       [N_bad]    excluded unit indices
    good_mask           [N_total]  boolean mask over original units

Usage in Figure 2
------------------
  - Scatter plot: depth_from_l5 vs. tuning metric, colored by exh_inh
  - Population histograms: depth distribution of E vs I cells
  - Tuning curves stratified by cell type and depth bin
"""

import sys, os
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))

import os
import numpy as np
from pathlib import Path

# ---- reuse H5 loader from preprocess.py --------------------
import h5py

def load_h5(path, fields=None):
    def _load(h5file, path, fields):
        out = {}
        for key, item in h5file[path].items():
            if fields is not None and key not in fields:
                continue
            if isinstance(item, h5py._hl.dataset.Dataset):
                out[key] = item[()]
            elif isinstance(item, h5py._hl.group.Group):
                out[key] = _load(h5file, path + key + "/", fields)
        return out
    with h5py.File(path, "r") as f:
        return _load(f, "/", fields)


# ============================================================
# CONFIGURE — all paths via config.py
# ============================================================
from config import cfg

FILE_IDS  = cfg.FILE_IDS
# ============================================================


def _find_dt025(file_id, raw_dir=None):
    """Search for the dt025 H5 file in multiple locations."""
    if raw_dir is None:
        raw_dir = str(cfg.gdrive_raw)
    date = file_id.split("_")[0]
    candidates = [
        f"{raw_dir}/{date}/{file_id}_ModelData_dt025_rawWorldCam_2ds.h5",
        f"{raw_dir}/{file_id}_ModelData_dt025_rawWorldCam_2ds.h5",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def extract_unit_info(file_id, raw_dir=None, save_dir=None):
    """
    Extract depth, E/I classification from dt025 H5 file.

    Handles both formats:
      - exh_inh indexed over ALL units (old format): apply bad_units mask
      - exh_inh indexed over GOOD units only (new format): use directly

    The correct format is detected by comparing len(exh_inh) to
    n_total_nsp - n_bad vs n_total_nsp.
    """
    if save_dir is None:
        save_dir = str(cfg.unit_info_dir)

    old_h5 = _find_dt025(file_id, raw_dir)
    if old_h5 is None:
        raise FileNotFoundError(
            f"dt025 H5 not found for {file_id}. Searched in {raw_dir}")

    print(f"\nExtracting unit info: {file_id}")
    print(f"  Source: {old_h5}")

    data = load_h5(old_h5)
    bad_units = data["bad_units"]
    n_bad = len(bad_units)

    # Determine total neuron count from model_nsp if available
    if "model_nsp" in data:
        n_total = data["model_nsp"].shape[1]
    elif "unit_nums" in data:
        n_total = len(data["unit_nums"])
    else:
        n_total = len(data["exh_inh"]) + n_bad  # best guess

    n_good = n_total - n_bad
    exh_inh_raw = data["exh_inh"].ravel()
    depth_raw = data["Wn_depth_from_layer5"].ravel()

    # Detect if already filtered to good units
    if len(exh_inh_raw) == n_good:
        print(f"  exh_inh already indexed over good units ({n_good})")
        exh_inh = exh_inh_raw
        depth_from_l5 = depth_raw
    elif len(exh_inh_raw) == n_total:
        print(f"  exh_inh indexed over all units ({n_total}), filtering...")
        bad_set = set(bad_units.tolist())
        good_mask = np.array([i not in bad_set for i in range(n_total)])
        exh_inh = exh_inh_raw[good_mask]
        depth_from_l5 = depth_raw[good_mask]
    else:
        raise ValueError(
            f"exh_inh length ({len(exh_inh_raw)}) matches neither "
            f"n_good ({n_good}) nor n_total ({n_total})")

    n_exc = int((exh_inh == 1).sum())
    n_inh = int((exh_inh != 1).sum())

    print(f"  Units: {n_total} total, {n_good} good ({n_bad} excluded)")
    print(f"  Exc: {n_exc}  Inh: {n_inh}")
    print(f"  Depth: [{depth_from_l5.min():.0f}, {depth_from_l5.max():.0f}] um from L5")

    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"unit_info_{file_id}.npz")
    np.savez(out_path,
             depth_from_l5=depth_from_l5,
             exh_inh=exh_inh,
             unit_nums_bad=bad_units,
             n_total=n_total,
             n_good=n_good,
             n_exc=n_exc,
             n_inh=n_inh)
    print(f"  Saved -> {out_path}")
    return dict(depth_from_l5=depth_from_l5, exh_inh=exh_inh,
                unit_nums_bad=bad_units, n_total=n_total,
                n_good=n_good, n_exc=n_exc, n_inh=n_inh,
                file_id=file_id)


def load_unit_info(file_id, save_dir=None):
    """Load pre-computed unit info for a session."""
    if save_dir is None:
        save_dir = str(cfg.unit_info_dir)
    path = os.path.join(save_dir, f"unit_info_{file_id}.npz")
    d    = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def add_model_metric_to_units(unit_info, metric_array, metric_name="corr"):
    """
    Attach a per-neuron model metric (e.g., Pearson r) to unit_info.
    metric_array: [N_good] array aligned to good units.
    Returns augmented dict.
    """
    assert len(metric_array) == unit_info["n_good"], \
        f"Metric length {len(metric_array)} != n_good {unit_info['n_good']}"
    unit_info[metric_name] = metric_array
    return unit_info


def plot_depth_vs_metric(unit_infos, metric="corr",
                         depth_bins=None, save_path=None):
    """
    Figure 2 panel: model performance stratified by cortical depth and cell type.

    unit_infos: list of dicts from extract_unit_info(), each with metric added.
    """
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=False)

    exc_colors = {"070921_J553RT": "#2166ac",
                  "110421_J569LT": "#4dac26",
                  "101521_J559NC": "#d01c8b"}
    inh_colors = {"070921_J553RT": "#92c5de",
                  "110421_J569LT": "#b8e186",
                  "101521_J559NC": "#f1b6da"}

    # Panel A: depth vs metric scatter, colored by E/I
    ax = axes[0]
    for ui in unit_infos:
        fid   = ui["file_id"]
        depth = ui["depth_from_l5"]
        met   = ui[metric]
        ei    = ui["exh_inh"]
        exc_m = ei == 1

        ax.scatter(met[exc_m],  depth[exc_m],
                   color=exc_colors[fid], alpha=0.4, s=8, label=f"{fid} Exc")
        ax.scatter(met[~exc_m], depth[~exc_m],
                   color=inh_colors[fid], alpha=0.4, s=8, marker="^",
                   label=f"{fid} Inh")

    ax.axhline(0, color="k", lw=0.8, ls="--", label="Layer 5")
    ax.set_xlabel(f"Model performance ({metric})")
    ax.set_ylabel("Depth from layer 5 (µm)")
    ax.set_title("Model performance by cortical depth")
    ax.legend(fontsize=7, ncol=2)

    # Panel B: mean metric by depth bin and cell type
    ax2 = axes[1]
    if depth_bins is None:
        depth_bins = np.arange(-400, 200, 50)

    bin_centers = 0.5 * (depth_bins[:-1] + depth_bins[1:])

    for ui in unit_infos:
        fid   = ui["file_id"]
        depth = ui["depth_from_l5"]
        met   = ui[metric]
        ei    = ui["exh_inh"]

        for label, mask, ls in [("Exc", ei == 1, "-"), ("Inh", ei != 1, "--")]:
            means, sems = [], []
            for lo, hi in zip(depth_bins[:-1], depth_bins[1:]):
                bin_mask = mask & (depth >= lo) & (depth < hi)
                if bin_mask.sum() >= 3:
                    vals = met[bin_mask]
                    means.append(np.nanmean(vals))
                    sems.append(np.nanstd(vals) / np.sqrt(bin_mask.sum()))
                else:
                    means.append(np.nan)
                    sems.append(np.nan)

            means = np.array(means)
            sems  = np.array(sems)
            color = exc_colors[fid] if label == "Exc" else inh_colors[fid]
            ax2.plot(means, bin_centers, color=color, ls=ls, lw=1.5,
                     label=f"{fid.split('_')[1]} {label}")
            valid = ~np.isnan(means)
            ax2.fill_betweenx(
                bin_centers[valid],
                means[valid] - sems[valid],
                means[valid] + sems[valid],
                color=color, alpha=0.15
            )

    ax2.axhline(0, color="k", lw=0.8, ls="--")
    ax2.set_xlabel(f"Mean {metric}")
    ax2.set_ylabel("Depth from layer 5 (µm)")
    ax2.set_title("Mean performance by depth bin")
    ax2.legend(fontsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved → {save_path}")
    plt.show()
    return fig


def summarize_unit_info(unit_infos):
    """Print a summary table across sessions."""
    print(f"\n{'='*55}")
    print(f"{'Session':<20} {'N_total':>8} {'N_good':>8} "
          f"{'N_exc':>7} {'N_inh':>7}")
    print(f"{'-'*55}")
    for ui in unit_infos:
        print(f"{ui['file_id']:<20} {ui['n_total']:>8} {ui['n_good']:>8} "
              f"{ui['n_exc']:>7} {ui['n_inh']:>7}")
    print(f"{'='*55}")


def explore_h5(file_id, raw_dir=None):
    """
    Open the dt025 H5 file for a session and list all keys with shapes.
    Use this to discover the waveform field name before running extraction.
    """
    if raw_dir is None:
        raw_dir = str(cfg.gdrive_raw)
    date = file_id.split("_")[0]
    old_h5 = f"{raw_dir}/{date}/{file_id}_ModelData_dt025_rawWorldCam_2ds.h5"

    print(f"\nExploring: {old_h5}")
    if not os.path.exists(old_h5):
        print(f"  FILE NOT FOUND. Check raw_dir or Google Drive sync.")
        return

    data = load_h5(old_h5)
    print(f"  Found {len(data)} top-level keys:\n")
    for key, val in sorted(data.items()):
        if hasattr(val, 'shape'):
            print(f"    {key:<35} {str(val.shape):<20} {val.dtype}")
        elif isinstance(val, dict):
            print(f"    {key:<35} (group, {len(val)} sub-keys)")
            for sk, sv in sorted(val.items()):
                if hasattr(sv, 'shape'):
                    print(f"      {sk:<33} {str(sv.shape):<20} {sv.dtype}")
        else:
            print(f"    {key:<35} {type(val).__name__}")

    # Highlight likely waveform keys
    waveform_hints = [k for k in data.keys()
                      if any(w in k.lower() for w in ['waveform', 'wave', 'wf', 'spike_shape'])]
    if waveform_hints:
        print(f"\n  Likely waveform key(s): {waveform_hints}")
    else:
        print(f"\n  No obvious waveform key found. Check sub-groups above.")

    # Check for E/I and depth
    for expected in ['exh_inh', 'bad_units', 'Wn_depth_from_layer5']:
        status = "FOUND" if expected in data else "MISSING"
        print(f"  {expected}: {status}")

    return data


# ---- Entry point --------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--file_ids", nargs="+", default=FILE_IDS)
    p.add_argument("--raw_dir",  default=str(cfg.gdrive_raw))
    p.add_argument("--save_dir", default=str(cfg.unit_info_dir))
    p.add_argument("--explore",  action="store_true",
                   help="Just list all keys in the dt025 H5 file (discovery mode)")
    args = p.parse_args()

    if args.explore:
        for fid in args.file_ids:
            explore_h5(fid, raw_dir=args.raw_dir)
    else:
        unit_infos = []
        for fid in args.file_ids:
            ui = extract_unit_info(fid, raw_dir=args.raw_dir, save_dir=args.save_dir)
            unit_infos.append(ui)
        summarize_unit_info(unit_infos)
