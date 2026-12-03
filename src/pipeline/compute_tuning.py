"""
compute_tuning.py — Extract all tuning metrics from grating replay results.
================================================================================
Run after overnight grating replay completes.

Input:  results/{ARCH}/grating_replay/grating_mean_{state}.pkl
        results/{ARCH}/grating_replay/grating_time_{state}.pkl
Output: results/{ARCH}/tuning_metrics/tuning_all_states.pkl

The output pkl contains per-neuron metrics for EVERY state, enabling:
  - Fig 2: cell-type differences (stationary state)
  - Fig 3: locomotion modulation (speed_stationary vs speed_running)
  - Behavioral sweep: which variables modulate tuning (all states)
"""
import sys, os, pickle, numpy as np
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))

from config import cfg
from src.config_no_shifter import cfg_ns as _cfg_ns

# _active_cfg is set to cfg_ns in __main__ when --noshifter is passed; defaults to cfg.
_active_cfg = cfg

from analysis_tuning import (
    compute_circular_sd, fit_ori_two_gaussian, fit_sf_dog, fit_contrast_naka_rushton,
    compute_f1_f0, compute_f1_f0_cosfit,
    paired_test, unpaired_test, significance_stars,
)

oris = np.arange(0, 360, 5)
sfs = np.array(cfg.SPATIAL_FREQS, dtype=float)
sfs_nz = sfs[sfs > 0]
sfs_nz_idx = np.where(sfs > 0)[0]
contrasts = np.array(cfg.CONTRASTS)
n_ori, n_sf, n_c = len(oris), len(sfs), len(contrasts)

# Temporal structure of grating_time clips:
#   clip 0          : all seq_len=5 input frames are blank  → true baseline
#   clips 1–4       : mix of blank + grating (onset transients)
#   clips GRAT_START+ : all 5 input frames are grating → use for F1/F0
# BLANK_FRAMES = total video blank frames prepended before grating
# GRAT_CLIP_START   = first clip whose input window is fully within grating
BLANK_FRAMES    = 5   # blank frames in the video (= seq_len)
GRAT_CLIP_START = 5   # = BLANK_FRAMES: first all-grating clip index

# ============================================================
# Orientation metrics (vectorized over neurons)
# ============================================================

def osi_pref_orth(resp_by_ori):
    """OSI = (R_pref - R_orth) / (R_pref + R_orth). Input: [n_ori, N]."""
    n, N = resp_by_ori.shape
    p = resp_by_ori.argmax(axis=0)
    o = (p + n // 4) % n
    rp = resp_by_ori[p, np.arange(N)]
    ro = resp_by_ori[o, np.arange(N)]
    return (rp - ro) / (rp + ro + 1e-10)


def osi_vector(resp_by_ori):
    """Vector-based OSI. Input: [n_ori, N]."""
    theta = np.deg2rad(oris * 2)
    z = np.exp(1j * theta[:, None]) * resp_by_ori
    return np.abs(z.sum(axis=0)) / (resp_by_ori.sum(axis=0) + 1e-10)


def dsi_pref_null(resp_by_dir):
    """DSI = (R_pref - R_null) / (R_pref + R_null). Input: [n_ori, N]."""
    n, N = resp_by_dir.shape
    p = resp_by_dir.argmax(axis=0)
    nu = (p + n // 2) % n
    rp = resp_by_dir[p, np.arange(N)]
    rn = resp_by_dir[nu, np.arange(N)]
    return (rp - rn) / (rp + rn + 1e-10)


def dsi_vector(resp_by_dir):
    """Vector-based DSI. Input: [n_ori, N]."""
    theta = np.deg2rad(oris)
    z = np.exp(1j * theta[:, None]) * resp_by_dir
    return np.abs(z.sum(axis=0)) / (resp_by_dir.sum(axis=0) + 1e-10)


# ============================================================
# Extract orientation response at best SF
# ============================================================

def get_ori_at_peak_sf(R, top_k_contrasts=2):
    """
    Orientation tuning at each neuron's best SF, averaged over top-K contrasts.
    R: [n_ori, n_sf, n_c, N]
    Returns: [n_ori, N]
    """
    N = R.shape[-1]
    # Average top-K contrasts
    sf_nz = R[:, sfs_nz_idx, -top_k_contrasts:, :].mean(axis=2)  # [n_ori, n_sf_nz, N]
    # Best SF per neuron (mean across orientations)
    best = sf_nz.mean(axis=0).argmax(axis=0)  # [N]
    out = np.zeros((n_ori, N))
    for ni in range(N):
        out[:, ni] = sf_nz[:, best[ni], ni]
    return out


def get_ori_avg_all_sf(R):
    """Orientation tuning averaged across all non-zero SFs, max contrast."""
    return R[:, sfs_nz_idx, -1, :].mean(axis=1)


# ============================================================
# Core: compute all metrics for one state
# ============================================================

def compute_all_metrics(R, R_time=None, state_name=""):
    """
    Compute all tuning metrics from a response tensor.

    R:      [n_ori, n_sf, n_c, N] — mean responses
    R_time: dict {(ori, sf, c): [n_clips, N]} — time-resolved (optional, for F1/F0)

    Returns dict of arrays, all [N]:
        fr_mean, osi_po, osi_vec, dsi_pn, dsi_vec, tw,
        sf_pref, sf_bw, sf_r2, sf_is_lp, sf_ok,
        crf_n, crf_c50, crf_ok,
        f1f0 (if R_time provided),
        pref_ori, pref_sf_idx
    """
    N = R.shape[-1]
    print(f"  Computing metrics for '{state_name}' ({N} neurons)...", flush=True)

    # --- Mean FR (Hz) ---
    # R is in spike-counts per DT bin; divide by cfg.DT so fr_mean is in Hz, matching
    # the tuning-curve panels which plot R/DT. (Was previously stored in counts/bin,
    # ~20.8x too small — bug fixed 2026-06; see Figure-4 FR-units diagnosis.)
    fr_mean = R[:, sfs_nz_idx, -1, :].mean(axis=(0, 1)) / cfg.DT

    # --- Orientation tuning at peak SF (top 2 contrasts) ---
    ori_resp = get_ori_at_peak_sf(R, top_k_contrasts=2)
    osi_po = osi_pref_orth(ori_resp)
    osi_vec = osi_vector(ori_resp)
    tw = compute_circular_sd(ori_resp, oris)
    # Literature-comparable tuning width, ADDITIVE — `tw` above is unchanged and still stored.
    # Sum-of-two-Gaussians (Niell & Stryker 2008; Atallah et al. 2012); they report the
    # half-width at half-maximum above baseline = sigma*sqrt(2 ln 2).
    tw_sigma = np.full(N, np.nan); tw_hwhm = np.full(N, np.nan); tw_fit_r2 = np.full(N, np.nan)
    for ni in range(N):
        _f = fit_ori_two_gaussian(ori_resp[:, ni], oris)
        if _f["success"]:
            tw_sigma[ni] = _f["sigma"]; tw_hwhm[ni] = _f["hwhm"]; tw_fit_r2[ni] = _f["r2"]
    pref_ori = oris[ori_resp.argmax(axis=0)]

    # --- DSI at all SFs averaged (best method from M3.0) ---
    ori_allsf = get_ori_avg_all_sf(R)
    dsi_pn = dsi_pref_null(ori_allsf)
    dsi_vec = dsi_vector(ori_allsf)

    # --- SF tuning: DoG fit at preferred orientation, max contrast ---
    sf_nz_r = R[:, sfs_nz_idx, -1, :]
    best_sf_idx = sf_nz_r.mean(axis=0).argmax(axis=0)
    pref_ori_idx = np.zeros(N, dtype=int)
    for ni in range(N):
        pref_ori_idx[ni] = R[:, sfs_nz_idx[best_sf_idx[ni]], -1, ni].argmax()

    sf_pref = np.full(N, np.nan)
    sf_bw = np.full(N, np.nan)
    sf_r2 = np.full(N, np.nan)
    sf_is_lp = np.zeros(N, dtype=bool)
    sf_ok = np.zeros(N, dtype=bool)

    for ni in range(N):
        curve = R[pref_ori_idx[ni], sfs_nz_idx, -1, ni]
        fit = fit_sf_dog(sfs_nz, curve)
        if fit["success"]:
            sf_pref[ni] = fit["sf_pref"]
            sf_bw[ni] = fit["bw_octaves"]
            sf_r2[ni] = fit["r2"]
            sf_is_lp[ni] = fit["is_lowpass"]
            sf_ok[ni] = True

    # --- Contrast: Naka-Rushton at preferred ori + best SF ---
    crf_n = np.full(N, np.nan)
    crf_c50 = np.full(N, np.nan)
    crf_ok = np.zeros(N, dtype=bool)

    for ni in range(N):
        bsf = sfs_nz_idx[best_sf_idx[ni]]
        crf = R[pref_ori_idx[ni], bsf, :, ni]
        fit = fit_contrast_naka_rushton(contrasts, crf)
        if fit["success"]:
            crf_n[ni] = fit["exponent_n"]
            crf_c50[ni] = fit["c50"]
            crf_ok[ni] = True

    # --- F1/F0 (if time-resolved data available) ---
    # Clip structure: clip 0 = all-blank input (true baseline).
    # Clips 1–4 mix blank+grating (onset). Clips GRAT_CLIP_START+ are fully grating.
    # → use clip 0 as blank baseline; clips GRAT_CLIP_START: for F1/F0.
    # VERIFIED 2026-09-22: clip 0 is a genuine blank response, not a warm-up artefact. Per neuron
    # it is bit-identical to the steady-state response in the CONTRAST-0 condition (which renders
    # uniform grey): r = 1.0000, max |diff| = 0. The 5.7 -> 18.2 Hz ramp across clips 0-4 is the
    # grating progressively entering the input window, exactly as described above.
    #
    # Condition selection: use DoG-preferred NON-ZERO SF at preferred orientation.
    # SF=0 is a full-field luminance flicker (not a spatial grating) and gives
    # artificially high F1/F0 driven by temporal luminance modulation, not phase
    # selectivity. Exclude SF=0 from F1/F0 condition lookup.
    #
    # Primary method: cosine fit (Carandini & Ferster 2000) — fits exactly at TF Hz,
    # no spectral leakage. DFT retained for comparison (1.894 Hz bin ≠ 2.0 Hz → ~18%
    # underestimate of F1 due to leakage).
    f1f0         = np.full(N, np.nan)   # cosfit, pref condition, raw F0
    # NOT a primary statistic: an order statistic over ~800 conditions, so it is not comparable
    # with the conventional preferred-condition definition and sits ~30x above it (median 0.52
    # vs 0.017 on BehavioralTwinV1). Use `f1f0` for anything that must match the literature
    # convention (F1/F0 at the preferred orientation and SF).
    f1f0_max     = np.full(N, np.nan)   # cosfit, max across all ori×nz_SF, raw F0 (order stat)
    f1f0_dft     = np.full(N, np.nan)   # DFT method at pref condition (comparison)
    f1f0_driven  = np.full(N, np.nan)   # cosfit, pref condition, blank-subtracted F0
    blank_resp   = np.full(N, np.nan)   # spontaneous rate (clip 0, all-blank input)
    if R_time is not None:
        max_c = float(max(contrasts))

        # --- Pass 1: pref-condition F1/F0 (one condition per neuron) ---
        for ni in range(N):
            po     = oris[pref_ori_idx[ni]]
            sf_val = sfs[sfs_nz_idx[best_sf_idx[ni]]]
            key    = (po, float(sf_val), max_c)

            tr = None
            if key in R_time:
                tr = R_time[key][:, ni:ni+1]
            else:
                for k, v in R_time.items():
                    if (abs(k[0]-po) < 0.1 and abs(k[1]-sf_val) < 0.1
                            and abs(k[2]-max_c) < 0.01):
                        tr = v[:, ni:ni+1]; break

            if tr is None or len(tr) <= GRAT_CLIP_START + 5:
                continue

            blank_r = float(tr[0, 0])
            blank_resp[ni] = blank_r
            tr_grat = tr[GRAT_CLIP_START:]

            f0_arr, f1_arr, ratio_cos = compute_f1_f0_cosfit(tr_grat, cfg.TEMPORAL_FREQ, cfg.DT)
            f1f0[ni] = float(np.ravel(ratio_cos)[0])

            _, f1_dft, ratio_dft = compute_f1_f0(tr_grat, cfg.TEMPORAL_FREQ, cfg.DT)
            f1f0_dft[ni] = float(np.ravel(ratio_dft)[0])

            f0_val    = float(f0_arr[0])
            f0_driven = f0_val - blank_r
            f1_val    = float(f1_arr[0])
            if f0_driven > 0.05:
                f1f0_driven[ni] = f1_val / (f0_driven + 1e-12)

        # --- Pass 2: max F1/F0 across all ori × nz_SF at max contrast ---
        # Vectorised: process all N neurons at once per condition key.
        print(f"    Computing f1f0_max over {sum(1 for k in R_time if k[1]>0 and abs(k[2]-max_c)<0.01)} conditions...",
              flush=True)
        for key, tr_all in R_time.items():
            ori_v, sf_v, c_v = key
            if sf_v == 0 or abs(c_v - max_c) > 0.01:
                continue
            if tr_all.shape[0] <= GRAT_CLIP_START + 5:
                continue
            tr_grat = tr_all[GRAT_CLIP_START:]      # [T_grat, N]
            _, _, ratio = compute_f1_f0_cosfit(tr_grat, cfg.TEMPORAL_FREQ, cfg.DT)
            better = np.isfinite(ratio) & (ratio > np.nan_to_num(f1f0_max, nan=-1.0))
            f1f0_max = np.where(better, ratio, f1f0_max)
        f1f0_max = np.where(f1f0_max < 0, np.nan, f1f0_max)
        print(f"    f1f0_max: mean={np.nanmean(f1f0_max):.3f}  "
              f"median={np.nanmedian(f1f0_max):.3f}  "
              f">1.0: {(f1f0_max > 1.0).sum()}", flush=True)

    # --- SF tuning: DoG fit averaged across all orientations (robust bandwidth) ---
    sf_bw_allori   = np.full(N, np.nan)
    sf_bw_logg_allori = np.full(N, np.nan)
    sf_ok_allori   = np.zeros(N, dtype=bool)
    sf_islp_allori = np.zeros(N, dtype=bool)
    for ni in range(N):
        # Average SF tuning curve across all orientations at max contrast
        curve_allori = R[:, sfs_nz_idx, -1, ni].mean(axis=0)  # [n_sf_nz]
        fit = fit_sf_dog(sfs_nz, curve_allori)
        if fit["success"]:
            sf_bw_allori[ni]   = fit["bw_octaves"]
            sf_ok_allori[ni]   = True
            sf_islp_allori[ni] = fit["is_lowpass"]
            if fit.get("sf_pref", 0) > 0:
                sf_bw_logg_allori[ni] = fit["bw_octaves"]  # same as bw_octaves (log units)

    # --- LP classification: raw ratio method (SF=0 / best SF) ---
    sf0_resp = R[:, 0, -1, :].mean(axis=0)  # mean across ori at SF=0, max contrast
    sf_best_resp = R[:, sfs_nz_idx, -1, :].mean(axis=0).max(axis=0)  # best non-zero SF
    lp_ratio = sf0_resp / (sf_best_resp + 1e-10)

    # --- Preferred orientation: vector mean (continuous, not grid-snapped) ---
    theta_2 = np.deg2rad(oris * 2)  # double angle for orientation
    z_ori = (np.exp(1j * theta_2[:, None]) * ori_resp).sum(axis=0)
    pref_ori_continuous = np.rad2deg(np.angle(z_ori) / 2) % 180  # [0, 180) degrees

    # --- Preferred direction: vector mean (continuous) ---
    theta_1 = np.deg2rad(oris)
    z_dir = (np.exp(1j * theta_1[:, None]) * ori_resp).sum(axis=0)
    pref_dir_continuous = np.rad2deg(np.angle(z_dir)) % 360  # [0, 360) degrees

    result = {
        "fr_mean": fr_mean,
        "osi_po": osi_po, "osi_vec": osi_vec,
        "dsi_pn": dsi_pn, "dsi_vec": dsi_vec,
        "tw": tw,
        "sf_pref": sf_pref, "sf_bw": sf_bw, "sf_r2": sf_r2,
        "sf_is_lp": sf_is_lp, "sf_ok": sf_ok,
        "lp_ratio": lp_ratio,                    # raw SF0/SF_best ratio
        "tw_sigma": tw_sigma, "tw_hwhm": tw_hwhm, "tw_fit_r2": tw_fit_r2,
        "crf_n": crf_n, "crf_c50": crf_c50, "crf_ok": crf_ok,
        "f1f0": f1f0,               # cosfit, pref condition, raw F0
        "f1f0_max": f1f0_max,       # order statistic over all ori×nz_SF; NOT the primary metric
        "f1f0_dft": f1f0_dft,       # comparison: DFT method (biased by leakage)
        "f1f0_driven": f1f0_driven, # cosfit with blank-subtracted (driven) F0
        "blank_resp": blank_resp,   # spontaneous rate (clip 0, all-blank input)
        "pref_ori": pref_ori,                     # grid-snapped (deg, 0-355)
        "pref_ori_continuous": pref_ori_continuous, # vector mean (deg, 0-180)
        "pref_dir_continuous": pref_dir_continuous, # vector mean (deg, 0-360)
        "pref_sf_idx": best_sf_idx,
        "sf_bw_allori": sf_bw_allori, "sf_bw_logg_allori": sf_bw_logg_allori,
        "sf_ok_allori": sf_ok_allori, "sf_islp_allori": sf_islp_allori,
    }

    # Print summary
    print(f"    FR: {fr_mean.mean():.3f}, OSI_po: {osi_po.mean():.3f}, "
          f"DSI_pn: {dsi_pn.mean():.3f}, SF_pref: {np.nanmedian(sf_pref):.1f}, "
          f"SF fit: {sf_ok.sum()}/{N}, DoG_LP: {sf_is_lp.sum()}/{N}, "
          f"ratio_LP>{cfg.LP_THRESHOLD}: {(lp_ratio > cfg.LP_THRESHOLD).sum()}/{N}, "
          f"f1f0_max median: {np.nanmedian(f1f0_max):.3f}")
    return result


# ============================================================
# Load response tensor from grating pkl
# ============================================================

def load_grating_tensor(state_name, active_cfg=None):
    """Load grating results and build [n_ori, n_sf, n_c, N] tensor per mouse."""
    if active_cfg is None:
        active_cfg = _active_cfg
    mean_path = active_cfg.grating_dir / f"grating_mean_{state_name}.pkl"
    time_path = active_cfg.grating_dir / f"grating_time_{state_name}.pkl"

    if not mean_path.exists():
        return None, None

    with open(str(mean_path), "rb") as f:
        grating_mean = pickle.load(f)

    grating_time = None
    if time_path.exists():
        with open(str(time_path), "rb") as f:
            grating_time = pickle.load(f)

    tensors = {}
    time_dicts = {}
    for fid in active_cfg.FILE_IDS:
        if fid not in grating_mean:
            continue
        d = grating_mean[fid]
        N = next(iter(d.values())).shape[0]
        R = np.zeros((n_ori, n_sf, n_c, N))
        for oi, ori in enumerate(oris):
            for si, sf in enumerate(sfs):
                for ci, c in enumerate(contrasts):
                    key = (ori, float(sf), float(c))
                    if key in d:
                        R[oi, si, ci] = d[key]
        tensors[fid] = R
        if grating_time and fid in grating_time:
            time_dicts[fid] = grating_time[fid]

    return tensors, time_dicts


# ============================================================
# Main: compute metrics for all available states
# ============================================================

def run_all(active_cfg=None):
    """Compute tuning metrics for every available grating state.

    Parameters
    ----------
    active_cfg : config object, optional
        Config to use for paths / FILE_IDS.  Defaults to the module-level
        ``_active_cfg`` (which is ``cfg`` unless overridden at import time).
    """
    if active_cfg is None:
        active_cfg = _active_cfg

    # Load unit info
    all_ei = []
    for fid in active_cfg.FILE_IDS:
        ui = dict(np.load(str(active_cfg.unit_info_dir / f"unit_info_{fid}.npz"), allow_pickle=True))
        all_ei.append(ui["exh_inh"])
    all_ei = np.concatenate(all_ei)

    # Find all available states
    state_files = sorted(active_cfg.grating_dir.glob("grating_mean_*.pkl"))
    state_names = [f.stem.replace("grating_mean_", "") for f in state_files]
    print(f"Found {len(state_names)} states: {state_names}")

    # Compute metrics per state
    all_metrics = {}

    for state_name in state_names:
        print(f"\n{'='*60}")
        print(f"State: {state_name}")
        tensors, time_dicts = load_grating_tensor(state_name, active_cfg=active_cfg)
        if tensors is None:
            print(f"  SKIP: no data")
            continue

        # Pool across mice
        R_list = [tensors[fid] for fid in active_cfg.FILE_IDS if fid in tensors]
        R_pooled = np.concatenate(R_list, axis=-1)  # [n_ori, n_sf, n_c, N_total]

        # Pool time-resolved
        time_pooled = None
        if time_dicts:
            time_pooled = {}
            for fid in active_cfg.FILE_IDS:
                if fid not in time_dicts:
                    continue
                offset = sum(tensors[f].shape[-1] for f in active_cfg.FILE_IDS[:active_cfg.FILE_IDS.index(fid)] if f in tensors)
                N_fid = tensors[fid].shape[-1]
                for key, tr in time_dicts[fid].items():
                    if key not in time_pooled:
                        time_pooled[key] = np.zeros((tr.shape[0], R_pooled.shape[-1]))
                    time_pooled[key][:, offset:offset+N_fid] = tr

        metrics = compute_all_metrics(R_pooled, time_pooled, state_name)
        all_metrics[state_name] = metrics

    # Save
    save_data = {
        "metrics": all_metrics,
        "state_names": state_names,
        "cell_type": all_ei,
        "file_ids": active_cfg.FILE_IDS,
        "n_per_mouse": {fid: len(dict(np.load(str(active_cfg.unit_info_dir / f"unit_info_{fid}.npz")))["exh_inh"])
                        for fid in active_cfg.FILE_IDS},
        "sfs": sfs.tolist(),
        "sfs_nz": sfs_nz.tolist(),
        "oris": oris.tolist(),
        "contrasts": contrasts.tolist(),
    }

    save_path = active_cfg.tuning_dir / "tuning_all_states.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(save_path), "wb") as f:
        pickle.dump(save_data, f)
    print(f"\nSaved -> {save_path}")

    # Quick summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"States computed: {len(all_metrics)}")
    print(f"Neurons: {len(all_ei)} ({(all_ei==1).sum()} BW, {(all_ei!=1).sum()} NW)")
    if "speed_stationary" in all_metrics:
        m = all_metrics["speed_stationary"]
        print(f"\nStationary baseline:")
        print(f"  FR: {m['fr_mean'].mean():.3f}")
        print(f"  OSI (pref/orth): {m['osi_po'].mean():.3f}")
        print(f"  SF pref (DoG): {np.nanmedian(m['sf_pref']):.1f}")
        print(f"  SF fit success: {m['sf_ok'].sum()}/{len(m['sf_ok'])}")
        print(f"  Low-pass: {m['sf_is_lp'].sum()}/{len(m['sf_is_lp'])}")

    return save_data


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Compute tuning metrics from grating replay results.")
    p.add_argument("--noshifter", action="store_true",
                   help="Compute tuning metrics from BehavioralTwinV1NoShifter grating replay. "
                        "Reads from results/BehavioralTwinV1NoShifter/grating_replay/ and "
                        "writes to results/BehavioralTwinV1NoShifter/tuning_stationary/. "
                        "Original BehavioralTwinV1 results are untouched.")
    args = p.parse_args()

    if args.noshifter:
        print(f"[NoShifter mode] Architecture : {_cfg_ns.ARCHITECTURE_NAME}")
        print(f"[NoShifter mode] Grating dir  : {_cfg_ns.grating_dir}")
        print(f"[NoShifter mode] Tuning dir   : {_cfg_ns.tuning_dir}")
        run_all(active_cfg=_cfg_ns)
    else:
        run_all()
