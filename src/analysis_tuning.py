"""
analysis_tuning.py  —  Tuning analysis for Fig 2 and Fig 3
===========================================================
Standard tuning metrics computed from grating replay responses.
All methods follow established V1 physiology conventions.

Inputs (from grating_replay.py output):
  responses[file_id][state][ori][sf][contrast] = np.array [N_neurons]
  OR for time-resolved:
  responses_time[file_id][state][ori][sf][contrast] = np.array [T_bins, N_neurons]

Fig 2 metrics (single behavioral state, by cell type):
  - F1/F0 linearity index (from temporal response at TF=2Hz)
  - OSI: orientation selectivity index
  - DSI: direction selectivity index
  - Tuning width: circular SD of orientation tuning
  - SF preferred + octave bandwidth: log-Gaussian fit
  - Contrast response exponent: Naka-Rushton fit

Fig 3 metrics (two behavioral states, per neuron):
  - Mean evoked FR per state
  - OSI per state
  - SF bandwidth per state (log-Gaussian)
  - Preferred SF per state
  - Locomotion gain = FR_loco / FR_stat
  - Gain at below/at/above preferred SF
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import mannwhitneyu, wilcoxon


# ============================================================
# Orientation tuning metrics
# ============================================================

def compute_osi(responses_by_ori):
    """
    Orientation selectivity index.
    responses_by_ori: [N_ori, N_neurons]  mean FR at each orientation
    Returns: [N_neurons]

    OSI = (R_pref - R_orth) / (R_pref + R_orth)
    where orth = preferred + 90 degrees
    """
    n_ori, N = responses_by_ori.shape
    pref_idx  = responses_by_ori.argmax(axis=0)               # [N]
    orth_idx  = (pref_idx + n_ori // 4) % n_ori               # +90 deg
    r_pref    = responses_by_ori[pref_idx, np.arange(N)]
    r_orth    = responses_by_ori[orth_idx, np.arange(N)]
    denom     = r_pref + r_orth
    osi       = np.where(denom > 0, (r_pref - r_orth) / denom, 0.0)
    return np.clip(osi, 0, 1)


def compute_dsi(responses_by_dir):
    """
    Direction selectivity index.
    responses_by_dir: [N_dir, N_neurons]  full 0-360 deg tuning
    Returns: [N_neurons]

    DSI = (R_pref - R_anti) / (R_pref + R_anti)
    where anti = preferred + 180 degrees
    """
    n_dir, N  = responses_by_dir.shape
    pref_idx  = responses_by_dir.argmax(axis=0)
    anti_idx  = (pref_idx + n_dir // 2) % n_dir
    r_pref    = responses_by_dir[pref_idx, np.arange(N)]
    r_anti    = responses_by_dir[anti_idx, np.arange(N)]
    denom     = r_pref + r_anti
    dsi       = np.where(denom > 0, (r_pref - r_anti) / denom, 0.0)
    return np.clip(dsi, 0, 1)


def compute_circular_sd(responses_by_ori, orientations_deg):
    """
    Circular SD of orientation tuning (in degrees).
    responses_by_ori: [N_ori, N_neurons]
    orientations_deg: [N_ori]  0..360 (direction) or 0..180 (orientation)
    Returns: [N_neurons]
    """
    theta  = np.deg2rad(orientations_deg * 2)  # double for orientation
    R      = responses_by_ori                   # [N_ori, N]
    w      = R / (R.sum(axis=0, keepdims=True) + 1e-12)
    sin_mean = (w * np.sin(theta)[:, None]).sum(axis=0)
    cos_mean = (w * np.cos(theta)[:, None]).sum(axis=0)
    r_mean   = np.sqrt(sin_mean**2 + cos_mean**2)
    r_mean   = np.clip(r_mean, 0, 1 - 1e-8)
    circ_sd  = np.rad2deg(np.sqrt(-2 * np.log(r_mean))) / 2  # back to orientation
    return circ_sd


def fit_ori_two_gaussian(responses_by_ori, orientations_deg, n_restarts=3):
    """
    Sum-of-two-Gaussians orientation fit, as in Niell & Stryker (2008) and Atallah et al. (2012).

    Two Gaussians forced to peak 180 deg apart with a SHARED width sigma but unequal amplitudes
    (A_pref, A_null, capturing direction selectivity) on a constant baseline B:

        R(theta) = B + A*exp(-d(theta, mu)^2 / 2 sigma^2) + A*r*exp(-d(theta, mu+180)^2 / 2 sigma^2)

    with d the circular distance in the 360 deg DIRECTION domain. Both papers report the
    half-width at half-maximum measured ABOVE the baseline, which for a Gaussian is
    sigma * sqrt(2 ln 2) = 1.1774 * sigma.

    This is deliberately NOT the same quantity as `compute_circular_sd`: circular SD is computed
    on the normalized raw curve, so an orientation-independent response component inflates it.
    Niell & Stryker argue against circular variance for exactly that reason (it "combines aspects
    of both depth of modulation and tuning width into one value"). Both are stored so the two can
    be compared; nothing that used `tw` changes.

    Returns dict: {sigma, hwhm, mu, r2, success}. hwhm and sigma are in degrees.
    """
    theta = np.asarray(orientations_deg, dtype=float)
    y = np.asarray(responses_by_ori, dtype=float)
    if y.size != theta.size or not np.all(np.isfinite(y)) or np.ptp(y) <= 0:
        return dict(sigma=np.nan, hwhm=np.nan, mu=np.nan, r2=np.nan, success=False)

    def _circdist(a, b, period=360.0):
        d = np.abs((a - b) % period)
        return np.minimum(d, period - d)

    def _model(th, amp, ratio, mu, sigma, base):
        return (base + amp * np.exp(-_circdist(th, mu) ** 2 / (2 * sigma ** 2))
                     + amp * ratio * np.exp(-_circdist(th, mu + 180.0) ** 2 / (2 * sigma ** 2)))

    mu_peak = float(theta[np.argmax(y)])
    best = dict(sigma=np.nan, hwhm=np.nan, mu=np.nan, r2=-np.inf, success=False)
    for mu0 in (mu_peak, (mu_peak + 180.0) % 360.0):
        for s0 in np.linspace(12.0, 45.0, n_restarts):
            try:
                popt, _ = curve_fit(
                    _model, theta, y,
                    p0=[np.ptp(y), 0.5, mu0, s0, max(float(y.min()), 0.0)],
                    bounds=([0, 0, -360, 2, -np.inf], [np.inf, 1, 720, 120, np.inf]),
                    maxfev=20000)
                resid = y - _model(theta, *popt)
                r2 = 1.0 - np.sum(resid ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
                if r2 > best["r2"]:
                    best = dict(sigma=float(popt[3]), hwhm=float(popt[3] * 1.1774),
                                mu=float(popt[2] % 360.0), r2=float(r2), success=True)
            except Exception:
                pass
    if not np.isfinite(best["r2"]):
        best["r2"] = np.nan
    return best


# ============================================================
# Spatial frequency tuning — log-Gaussian fit
# ============================================================

def log_gaussian(sf, r_max, sf_pref, sigma, r_baseline):
    """Log-Gaussian SF tuning function."""
    return r_baseline + r_max * np.exp(
        -0.5 * (np.log2(np.maximum(sf, 1e-6) / np.maximum(sf_pref, 1e-6)))**2
        / (sigma**2)
    )


def fit_sf_log_gaussian(sf_vals, responses_n):
    """
    Fit log-Gaussian to SF tuning curve for one neuron.
    sf_vals:      [N_sf] spatial frequency values (cpd)
    responses_n:  [N_sf] mean FR at each SF

    Returns dict: {sf_pref, bw_octaves, r_max, r_baseline, success}
    """
    sf_vals = np.array(sf_vals, dtype=float)
    resp    = np.array(responses_n, dtype=float)

    # Skip zero SF (blank)
    valid = sf_vals > 0
    sf_v  = sf_vals[valid]
    rv    = resp[valid]

    if len(sf_v) < 3 or rv.max() < 0.1:
        return dict(sf_pref=np.nan, bw_octaves=np.nan,
                    r_max=np.nan, r_baseline=np.nan, success=False)

    # Initial guess
    p0 = [rv.max() - rv.min(),
          sf_v[rv.argmax()],
          1.5,
          max(rv.min(), 0)]
    bounds = ([0, sf_v.min()*0.5, 0.1, 0],
              [rv.max()*3, sf_v.max()*2, 5, rv.mean()])

    try:
        popt, _ = curve_fit(log_gaussian, sf_v, rv, p0=p0,
                            bounds=bounds, maxfev=2000)
        r_max, sf_pref, sigma, r_base = popt
        bw_octaves = 2 * sigma * np.sqrt(2 * np.log(2))  # FWHM in octaves
        return dict(sf_pref=float(sf_pref), bw_octaves=float(bw_octaves),
                    r_max=float(r_max), r_baseline=float(r_base), success=True)
    except Exception:
        return dict(sf_pref=np.nan, bw_octaves=np.nan,
                    r_max=np.nan, r_baseline=np.nan, success=False)


def fit_sf_population(sf_vals, responses):
    """
    Fit log-Gaussian to SF tuning for all neurons.
    sf_vals:   [N_sf]
    responses: [N_sf, N_neurons]
    Returns: dict of arrays [N_neurons]
    """
    N     = responses.shape[1]
    out   = dict(sf_pref=np.full(N, np.nan),
                 bw_octaves=np.full(N, np.nan),
                 r_max=np.full(N, np.nan),
                 r_baseline=np.full(N, np.nan),
                 success=np.zeros(N, dtype=bool))
    for i in range(N):
        fit = fit_sf_log_gaussian(sf_vals, responses[:, i])
        for k in fit:
            out[k][i] = fit[k]
    return out


# ============================================================
# Spatial frequency tuning — Difference of Gaussians (DoG) fit
# Following Niell & Stryker 2008, Hawken & Parker 1987
# ============================================================

def dog_sf(sf, a_e, sigma_e, a_i, sigma_i, baseline):
    """Difference of Gaussians SF tuning function.
    R(sf) = A_e * exp(-sf^2 / 2*sigma_e^2) - A_i * exp(-sf^2 / 2*sigma_i^2) + B
    Excitatory Gaussian (broad) minus inhibitory Gaussian (narrower) + baseline.
    """
    return (a_e * np.exp(-sf**2 / (2 * sigma_e**2 + 1e-12))
            - a_i * np.exp(-sf**2 / (2 * sigma_i**2 + 1e-12))
            + baseline)


def fit_sf_dog(sf_vals, responses_n):
    """
    Fit Difference of Gaussians to SF tuning curve for one neuron.
    sf_vals:      [N_sf] spatial frequency values (cycles per image width, >0)
    responses_n:  [N_sf] mean FR at each SF

    Returns dict: {sf_pref, bw_octaves, r2, a_e, sigma_e, a_i, sigma_i,
                   baseline, is_lowpass, success}

    Preferred SF = peak of fitted curve (argmax on fine grid).
    Bandwidth = FWHM in octaves from the fitted curve.
    Low-pass if fitted peak is at the lowest tested SF.
    """
    sf_vals = np.array(sf_vals, dtype=float)
    resp = np.array(responses_n, dtype=float)

    # Exclude SF=0 (full-field flicker)
    valid = sf_vals > 0
    sf_v = sf_vals[valid]
    rv = resp[valid]

    fail = dict(sf_pref=np.nan, bw_octaves=np.nan, r2=np.nan,
                a_e=np.nan, sigma_e=np.nan, a_i=np.nan, sigma_i=np.nan,
                baseline=np.nan, is_lowpass=False, success=False)

    if len(sf_v) < 4 or rv.max() - rv.min() < 0.005:
        return fail

    # Initial guesses
    peak_idx = rv.argmax()
    sf_peak = sf_v[peak_idx]
    r_range = rv.max() - rv.min()

    # a_e: excitatory amplitude (broad), sigma_e: excitatory width
    # a_i: inhibitory amplitude (narrower), sigma_i: inhibitory width
    p0 = [rv.max(),             # a_e
          sf_peak * 1.5,        # sigma_e (broader than peak)
          r_range * 0.3,        # a_i
          sf_peak * 0.5,        # sigma_i (narrower than peak)
          rv.min()]             # baseline

    bounds = ([0,       0.1,     0,       0.01,     -abs(rv.max())],
              [rv.max()*5, sf_v.max()*5, rv.max()*5, sf_v.max()*5, rv.max()*2])

    try:
        popt, _ = curve_fit(dog_sf, sf_v, rv, p0=p0, bounds=bounds, maxfev=5000)
        a_e, sigma_e, a_i, sigma_i, baseline = popt

        # Evaluate fitted curve on fine grid to find peak and bandwidth
        sf_fine = np.linspace(sf_v.min() * 0.5, sf_v.max() * 1.2, 2000)
        r_fit = dog_sf(sf_fine, *popt)

        # Preferred SF = peak of fitted curve
        sf_pref = sf_fine[r_fit.argmax()]
        r_max_fit = r_fit.max()

        # Low-pass: peak at lowest SF
        is_lowpass = sf_pref <= sf_v.min() * 1.1

        # Bandwidth: FWHM in octaves
        r_half = (r_max_fit + r_fit.min()) / 2
        above_half = sf_fine[r_fit >= r_half]
        if len(above_half) >= 2 and above_half[0] > 0:
            sf_low = above_half[0]
            sf_high = above_half[-1]
            bw_octaves = float(np.log2(sf_high / sf_low)) if sf_high > sf_low else np.nan
        else:
            bw_octaves = np.nan

        # R-squared
        r_predicted = dog_sf(sf_v, *popt)
        ss_res = np.sum((rv - r_predicted)**2)
        ss_tot = np.sum((rv - rv.mean())**2)
        r2 = 1 - ss_res / (ss_tot + 1e-12)

        return dict(sf_pref=float(sf_pref), bw_octaves=bw_octaves,
                    r2=float(r2),
                    a_e=float(a_e), sigma_e=float(sigma_e),
                    a_i=float(a_i), sigma_i=float(sigma_i),
                    baseline=float(baseline),
                    is_lowpass=bool(is_lowpass), success=True)
    except Exception:
        return fail


def fit_sf_dog_population(sf_vals, responses):
    """
    Fit DoG to SF tuning for all neurons.
    sf_vals:   [N_sf]
    responses: [N_neurons, N_sf]  (note: transposed from log-Gaussian convention)
    Returns: list of dicts, one per neuron
    """
    if responses.ndim == 2 and responses.shape[0] == len(sf_vals):
        # If passed as [N_sf, N_neurons], transpose
        responses = responses.T
    N = responses.shape[0]
    results = []
    for i in range(N):
        results.append(fit_sf_dog(sf_vals, responses[i]))
    return results


# ============================================================
# Contrast response — Naka-Rushton fit
# ============================================================

def naka_rushton(c, r_max, c50, n, r_baseline):
    """Naka-Rushton contrast response function."""
    return r_baseline + r_max * (c**n) / (c50**n + c**n + 1e-12)


def fit_contrast_naka_rushton(contrast_vals, responses_n):
    """
    Fit Naka-Rushton to contrast response for one neuron.
    contrast_vals: [N_contrast]  values in [0, 1]
    responses_n:   [N_contrast]  mean FR

    Returns dict: {r_max, c50, exponent_n, r_baseline, success}
    """
    c    = np.array(contrast_vals, dtype=float)
    resp = np.array(responses_n,   dtype=float)

    if resp.max() < 0.1:
        return dict(r_max=np.nan, c50=np.nan, exponent_n=np.nan,
                    r_baseline=np.nan, success=False)

    p0     = [resp.max(), 0.5, 2.0, max(resp.min(), 0)]
    bounds = ([0, 0.01, 0.5, 0],
              [resp.max()*3, 1.0, 10, resp.mean()])

    try:
        popt, _ = curve_fit(naka_rushton, c, resp, p0=p0,
                            bounds=bounds, maxfev=2000)
        r_max, c50, n_exp, r_base = popt
        return dict(r_max=float(r_max), c50=float(c50),
                    exponent_n=float(n_exp), r_baseline=float(r_base),
                    success=True)
    except Exception:
        return dict(r_max=np.nan, c50=np.nan, exponent_n=np.nan,
                    r_baseline=np.nan, success=False)


def fit_contrast_population(contrast_vals, responses):
    """responses: [N_contrast, N_neurons]"""
    N   = responses.shape[1]
    out = dict(r_max=np.full(N, np.nan), c50=np.full(N, np.nan),
               exponent_n=np.full(N, np.nan), r_baseline=np.full(N, np.nan),
               success=np.zeros(N, dtype=bool))
    for i in range(N):
        fit = fit_contrast_naka_rushton(contrast_vals, responses[:, i])
        for k in fit:
            out[k][i] = fit[k]
    return out


# ============================================================
# F1/F0 linearity index (from time-resolved temporal response)
# ============================================================

def compute_f1_f0(time_response, temporal_freq_hz, dt_s):
    """
    Compute F1/F0 linearity from time-resolved grating response (DFT method).

    time_response: [T_bins, N_neurons]  — should be GRATING-ONLY clips
                   (clip 0 = all-blank input is the true baseline; pass clips
                    from GRAT_CLIP_START onwards, i.e. tr[grat_start:])
    temporal_freq_hz: grating temporal frequency (Hz)
    dt_s: time bin duration (seconds, e.g. 0.048)

    Returns:
        f0: [N_neurons]  mean (DC) response during grating
        f1: [N_neurons]  amplitude at temporal_freq (DFT)
        f1_f0: [N_neurons]  linearity index (NaN where f0 <= 0.1)

    F1/F0 > 1 → simple cell (linear, phase-sensitive)
    F1/F0 < 1 → complex cell (nonlinear, phase-invariant)
    """
    T, N  = time_response.shape

    # F0: mean over grating period
    f0    = time_response.mean(axis=0)

    # F1: DFT amplitude at temporal_freq
    freqs = np.fft.rfftfreq(T, d=dt_s)
    fft   = np.fft.rfft(time_response, axis=0)           # [T//2+1, N]
    idx   = np.argmin(np.abs(freqs - temporal_freq_hz))
    f1    = 2 * np.abs(fft[idx]) / T                     # [N]

    f1_f0 = np.where(f0 > 0.1, f1 / (f0 + 1e-12), np.nan)
    return f0, f1, f1_f0


def compute_f1_f0_cosfit(time_response, temporal_freq_hz, dt_s):
    """
    Compute F1/F0 via least-squares cosine fit (Carandini & Ferster 2000 style).

    Fits: R(t) = A0 + A1*cos(2π*TF*t) + B1*sin(2π*TF*t)
    F0 = A0  (DC / mean)
    F1 = sqrt(A1² + B1²)  (amplitude of fundamental, phase-free)

    Advantages over DFT: exact frequency (no bin rounding), robust with short records.
    Disadvantages: slower (one fit per neuron).

    time_response: [T_bins, N_neurons]  — grating-only clips
    Returns: f0 [N], f1 [N], f1_f0 [N]
    """
    T, N  = time_response.shape
    t     = np.arange(T) * dt_s
    omega = 2 * np.pi * temporal_freq_hz

    # Design matrix: [1, cos(ωt), sin(ωt)]
    X = np.column_stack([
        np.ones(T),
        np.cos(omega * t),
        np.sin(omega * t),
    ])  # [T, 3]

    # Least-squares: β = (XᵀX)⁻¹ Xᵀ R
    XtXinv = np.linalg.inv(X.T @ X)          # [3, 3]
    beta   = XtXinv @ (X.T @ time_response)  # [3, N]

    f0   = beta[0]                            # DC component
    f1   = np.sqrt(beta[1]**2 + beta[2]**2)  # amplitude of fundamental

    f1_f0 = np.where(f0 > 0.1, f1 / (f0 + 1e-12), np.nan)
    return f0, f1, f1_f0


# ============================================================
# Fig 3 gain analysis
# ============================================================

def compute_locomotion_gain(fr_stat, fr_loco, min_fr=0.5):
    """
    Locomotion gain = FR_loco / FR_stat per neuron.
    Only computed for neurons with FR_stat > min_fr.
    Returns: gain [N], valid_mask [N]
    """
    valid = fr_stat > min_fr
    gain  = np.full(fr_stat.shape, np.nan)
    gain[valid] = fr_loco[valid] / (fr_stat[valid] + 1e-12)
    return gain, valid


def gain_by_preferred_sf_group(gain, sf_pref, n_groups=2):
    """
    Split neurons by preferred SF into low/high groups and compare gain.
    Returns: group_labels [N], group_gains list of arrays
    """
    valid    = np.isfinite(gain) & np.isfinite(sf_pref)
    sf_valid = sf_pref[valid]
    median   = np.median(sf_valid)
    labels   = np.full(len(gain), np.nan)
    labels[valid & (sf_pref < median)]  = 0  # low SF
    labels[valid & (sf_pref >= median)] = 1  # high SF
    low_gain  = gain[(labels == 0)]
    high_gain = gain[(labels == 1)]
    stat, p   = mannwhitneyu(low_gain[np.isfinite(low_gain)],
                              high_gain[np.isfinite(high_gain)],
                              alternative='two-sided')
    print(f"  Gain low-SF: {np.nanmedian(low_gain):.2f} vs "
          f"high-SF: {np.nanmedian(high_gain):.2f} (p={p:.4f})")
    return labels, low_gain, high_gain, p


def gain_below_at_above_preferred_sf(fr_stat_bysf, fr_loco_bysf,
                                      sf_pref_idx, sf_vals):
    """
    For each neuron, compute gain at the SF bin below, at, and above
    its preferred SF.

    fr_stat_bysf: [N_sf, N]
    fr_loco_bysf: [N_sf, N]
    sf_pref_idx:  [N]  index of preferred SF bin
    Returns: gain_below, gain_at, gain_above  each [N]
    """
    N         = fr_stat_bysf.shape[1]
    N_sf      = len(sf_vals)
    gain_at   = np.full(N, np.nan)
    gain_below= np.full(N, np.nan)
    gain_above= np.full(N, np.nan)

    for i in range(N):
        pi = int(sf_pref_idx[i])
        for arr, idx in [(gain_at, pi),
                          (gain_below, max(pi-1, 0)),
                          (gain_above, min(pi+1, N_sf-1))]:
            s = fr_stat_bysf[idx, i]
            l = fr_loco_bysf[idx, i]
            if s > 0.5:
                arr[i] = l / (s + 1e-12)

    return gain_below, gain_at, gain_above


def gain_by_sf_zone(R_base, R_comp, poi, sfs_nz, sfs_nz_idx, sfp_base, mask,
                    lo_frac=0.5, hi_frac=2.0, max_contrast_idx=-1):
    """Per-neuron FR gain (R_comp/R_base) along each neuron's preferred-orientation SF curve,
    averaged within three stimulus-SF zones relative to the neuron's *continuous* preferred SF
    `sfp_base`: below (<lo_frac·pref), at ([lo_frac,hi_frac]·pref), above (>hi_frac·pref).

    This is the Figure-4 gain-by-stim-SF mechanism computation (continuous-pref-SF zones), distinct
    from `gain_below_at_above_preferred_sf` (SF-index neighbours).

    R_base, R_comp : [n_ori, n_sf, n_c, N] grating-response tensors (counts or Hz; ratio cancels units)
    poi            : [N] preferred-orientation index per neuron
    sfs_nz         : nonzero SF values (same units as sfp_base); sfs_nz_idx : their indices into n_sf
    sfp_base       : [N] continuous preferred SF per neuron (baseline state)
    mask           : [N] bool — neurons to compute (e.g. bandpass)
    Returns gain_below, gain_at, gain_above each [N] (NaN where undefined).
    """
    N = R_base.shape[-1]
    below = np.full(N, np.nan); at = np.full(N, np.nan); above = np.full(N, np.nan)
    for ni in np.where(mask)[0]:
        cb = R_base[poi[ni], sfs_nz_idx, max_contrast_idx, ni]
        cl = R_comp[poi[ni], sfs_nz_idx, max_contrast_idx, ni]
        g = cl / (cb + 1e-4); sp = sfp_base[ni]
        if not np.isfinite(sp) or sp <= 0:
            continue
        bl = sfs_nz < lo_frac * sp
        am = (sfs_nz >= lo_frac * sp) & (sfs_nz <= hi_frac * sp)
        ab = sfs_nz > hi_frac * sp
        if bl.sum(): below[ni] = np.nanmean(g[bl])
        if am.sum(): at[ni]    = np.nanmean(g[am])
        if ab.sum(): above[ni] = np.nanmean(g[ab])
    return below, at, above


def corner_2x2_stats(g, l, p, b, mask, scale=1.0):
    """Matched-baseline 2×2 corner summary for one metric.

    g, l, p, b : [N] per-corner per-neuron arrays — G (ground), L (+locomotion), P (+pupil),
                 B (both). Returns (medians[G,L,P,B], additive_pred_for_B, p_interaction):
      - medians      : population medians over `mask` & finite-in-all-corners
      - additive_pred: med_L + med_P − med_G (additive expectation for B's median)
      - p_interaction: paired Wilcoxon of the per-neuron deviation (B−G)−((L−G)+(P−G)) vs 0
    """
    from scipy.stats import wilcoxon
    g = np.asarray(g, float) * scale; l = np.asarray(l, float) * scale
    p = np.asarray(p, float) * scale; b = np.asarray(b, float) * scale
    ok = mask & np.isfinite(g) & np.isfinite(l) & np.isfinite(p) & np.isfinite(b)
    meds = [float(np.median(g[ok])), float(np.median(l[ok])),
            float(np.median(p[ok])), float(np.median(b[ok]))]
    add_pred = meds[1] + meds[2] - meds[0]
    dev = (b[ok] - g[ok]) - ((l[ok] - g[ok]) + (p[ok] - g[ok]))
    p_int = float(wilcoxon(dev).pvalue) if dev.size >= 10 else float('nan')
    return meds, add_pred, p_int


# ============================================================
# Behavioral clamping values (Fig 3 / grating replay)
# ============================================================

def compute_clamp_values(data_root, file_ids, segment_num=10,
                          data_split="train", pct=90):
    """
    Compute behavioral clamping values from training data.
    Pools all mice and all segments.

    Clamp logic (from action plan):
      speed:   0 (stationary) | 90th pct (locomoting)
      others:  -90th pct | median | +90th pct

    Returns:
      clamp_values: dict with keys for each state:
        'stationary': {var: z-scored value}
        'locomoting': {var: z-scored value}
        'head_up':    {var: z-scored value}
        'head_down':  {var: z-scored value}
        'neutral':    {var: z-scored value}  (all at median)
      raw_dist:   dict {var: pooled raw values across all mice}
      stats:      dict {file_id: {var: {mean, std}}}  for z-scoring
    """
    import os

    BEHAV_VARS = ["speed", "pitch", "roll", "phi", "th", "eyerad"]
    DIFF_VARS  = ["pitch_diff", "roll_diff", "phi_diff", "th_diff", "eyerad_diff"]

    # Pool raw training values across all mice and segments
    raw = {v: [] for v in BEHAV_VARS}
    stats = {}

    for fid in file_ids:
        data_dir = (f"{data_root}/mouse-data-{segment_num}-segment-split-"
                    f"70-30-48ms/{fid}")
        stats[fid] = {}
        behav_stats = np.load(f"{data_dir}/behavior_stats.npz", allow_pickle=True)

        for v in BEHAV_VARS:
            arr_segs = []
            for seg_i in range(segment_num):
                path = f"{data_dir}/{data_split}_{v}_seg_{seg_i}.npy"
                if os.path.exists(path):
                    arr_segs.append(np.load(path))
            if arr_segs:
                arr = np.concatenate(arr_segs)
                arr = arr[np.isfinite(arr)]
                raw[v].append(arr)

            # Per-session z-score stats (from raw 16ms signal)
            s = behav_stats[v].item()
            stats[fid][v] = {"mean": s["mean"], "std": s["std"]}

    # Concatenate across mice
    raw_pooled = {v: np.concatenate(raw[v]) for v in BEHAV_VARS if raw[v]}

    # Compute pooled percentiles (before z-scoring)
    pct_lo  = {v: np.percentile(raw_pooled[v], 100-pct) for v in BEHAV_VARS}
    pct_hi  = {v: np.percentile(raw_pooled[v], pct) for v in BEHAV_VARS}
    med     = {v: np.median(raw_pooled[v]) for v in BEHAV_VARS}

    # Pooled mean/std for z-scoring (average session stats, approximation)
    pool_mean = {v: np.mean([stats[fid][v]["mean"] for fid in file_ids])
                 for v in BEHAV_VARS}
    pool_std  = {v: np.mean([stats[fid][v]["std"]  for fid in file_ids])
                 for v in BEHAV_VARS}

    def zscore(val, v):
        return (val - pool_mean[v]) / (pool_std[v] + 1e-8)

    # Build clamped state vectors (all diffs = 0)
    def build_state(overrides):
        """Start from median for all vars, override selected ones."""
        state = {v: zscore(med[v], v) for v in BEHAV_VARS}
        for v, raw_val in overrides.items():
            state[v] = zscore(raw_val, v)
        # Diff variables always 0 in steady state
        for dv in DIFF_VARS:
            state[dv] = 0.0
        return state

    clamp_values = {
        "stationary": build_state({"speed": 0.0}),
        "locomoting":  build_state({"speed": pct_hi["speed"]}),
        "head_up":     build_state({"speed": 0.0, "pitch": pct_hi["pitch"]}),
        "head_down":   build_state({"speed": 0.0, "pitch": pct_lo["pitch"]}),
        "neutral":     build_state({"speed": 0.0}),  # all at median
        # 2x2 interaction states
        "loco_head_up":   build_state({"speed": pct_hi["speed"],
                                       "pitch": pct_hi["pitch"]}),
        "loco_head_down": build_state({"speed": pct_hi["speed"],
                                       "pitch": pct_lo["pitch"]}),
    }

    # Print summary
    print("\nClamped behavioral states (z-scored):")
    print(f"  {'Variable':>10}  {'stat':>6}  {'loco':>6}  "
          f"{'head_up':>8}  {'head_down':>10}")
    for v in BEHAV_VARS:
        print(f"  {v:>10}  "
              f"{clamp_values['stationary'][v]:>6.2f}  "
              f"{clamp_values['locomoting'][v]:>6.2f}  "
              f"{clamp_values['head_up'][v]:>8.2f}  "
              f"{clamp_values['head_down'][v]:>10.2f}")

    return clamp_values, raw_pooled, stats


def plot_behavioral_distributions(raw_pooled, clamp_values,
                                   save_path=None):
    """
    Training data behavioral distributions with clamp value markers.
    One subplot per variable showing histogram + vertical lines for
    stationary/locomoting/head_up/head_down states.
    """
    import matplotlib.pyplot as plt

    var_labels = {
        "speed":  "Body speed (cm/s)",
        "pitch":  "Head pitch (rad)",
        "roll":   "Head roll (rad)",
        "phi":    "Vertical eye pos. (rad)",
        "th":     "Horizontal eye pos. (rad)",
        "eyerad": "Pupil radius (px)",
    }
    state_colors = {
        "stationary": "#4472C4",
        "locomoting":  "#E24B4A",
        "head_up":    "#2CA02C",
        "head_down":  "#FF7F0E",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.ravel()

    for i, (v, label) in enumerate(var_labels.items()):
        ax  = axes[i]
        arr = raw_pooled[v]
        ax.hist(arr, bins=80, color="#888", alpha=0.6, density=True)

        # Mark clamp values (convert back from z-score to raw for display)
        # We'll just annotate with z-score values in the title
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.set_title(f"{v}", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Training data behavioral distributions (pooled, all mice)",
                 fontsize=10)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved → {save_path}")
    plt.show()
    return fig


# ============================================================
# Statistics helpers
# ============================================================

def paired_test(x, y, alternative="two-sided"):
    """Wilcoxon signed-rank test for paired data, returns statistic and p."""
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5:
        return np.nan, np.nan
    stat, p = wilcoxon(x[valid], y[valid], alternative=alternative)
    return float(stat), float(p)


def unpaired_test(x, y, alternative="two-sided"):
    """Mann-Whitney U for unpaired data."""
    valid_x = x[np.isfinite(x)]
    valid_y = y[np.isfinite(y)]
    if len(valid_x) < 3 or len(valid_y) < 3:
        return np.nan, np.nan
    stat, p = mannwhitneyu(valid_x, valid_y, alternative=alternative)
    return float(stat), float(p)


def significance_stars(p):
    if p < 0.0001: return "****"
    if p < 0.001:  return "***"
    if p < 0.01:   return "**"
    if p < 0.05:   return "*"
    return "ns"

def behavior_clamp_response(var, z, cfg, *, sf_vals=(3.0, 8.0, 20.0), contrast=0.714, eps=1e-6):
    """
    Per-neuron evoked firing rate and high-SF bias at one behavioural clamp.

    Reads the behaviour x visual replay written by pipeline/grating_replay.py as
    ``results/<ARCH>/grating_replay/behavior_visual_<var>_z<±z>.pkl`` and returns, for every
    neuron (concatenated across mice in ``cfg.FILE_IDS`` order):

    ``fr_hz``
        mean evoked rate over orientations and ``sf_vals`` at ``contrast``.
    ``high_sf_bias``
        ``(R_high - R_low) / (R_high + R_low)`` at each neuron's PREFERRED ORIENTATION, where
        low/high are the first and last entries of ``sf_vals``. Responses are clipped at 0 first,
        so the index stays in [-1, 1].

    Feeds Figure 4I/4J. Previously duplicated as `_met` inside figure4_visual_modulation.ipynb
    and as `met()` in _seed_forest_4IJ.py.
    """
    import pickle
    import numpy as np
    path = cfg.results_dir / cfg.ARCHITECTURE_NAME / 'grating_replay' / \
        f'behavior_visual_{var}_z{z:+.2f}.pkl'
    d = pickle.load(open(path, 'rb'))
    fr, bias = [], []
    for fid in cfg.FILE_IDS:
        m = d[fid]
        oris = sorted({k[0] for k in m})
        a = np.array([[m[(o, sf, contrast)] for sf in sf_vals] for o in oris])   # [ori, sf, N]
        n = a.shape[-1]
        pref = a.mean(1).argmax(0)                       # preferred orientation per neuron
        c = np.clip(a[pref, :, np.arange(n)], 0, None)   # [N, sf] at that orientation
        fr.append(a.mean((0, 1)) / cfg.DT)
        bias.append((c[:, -1] - c[:, 0]) / (c[:, -1] + c[:, 0] + eps))
    return np.concatenate(fr), np.concatenate(bias)


def bootstrap_median_ci(x, n_boot=2000, seed=0, alpha=0.05):
    """
    Median of ``x``, a bootstrap CI of that median, and a signed-rank p against zero.

    Returns ``(median, lo, hi, p)``. NaNs are dropped first; ``p`` is NaN when fewer than six
    finite values remain, since Wilcoxon is not meaningful below that.

    Previously duplicated as `_ci` inside figure4_visual_modulation.ipynb and as `ci()` in
    _seed_forest_4IJ.py. The RNG is seeded per call, so repeated calls are reproducible and
    independent of how many times the function has already run — which was NOT true of the
    notebook version, whose generator was created once outside the function.
    """
    import numpy as np
    from scipy.stats import wilcoxon
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = [np.median(rng.choice(x, x.size)) for _ in range(n_boot)]
    p = wilcoxon(x).pvalue if x.size > 5 else np.nan
    return (float(np.median(x)), float(np.percentile(bs, 100 * alpha / 2)),
            float(np.percentile(bs, 100 * (1 - alpha / 2))), float(p))

def state_response_by_sf(state, cfg, *, orientation='average', ref=None):
    """
    Orientation-collapsed response per spatial frequency, at maximum contrast, for one clamp state.

    Reads the FULL grating replay (``results/<ARCH>/grating_replay/grating_mean_<state>.pkl``),
    which is 72 orientations x 12 SFs x 8 contrasts — the same grid panel H uses. This is the
    source Figure 4 should use throughout: the coarse behaviour x visual replay
    (:func:`behavior_clamp_response`) has only 12 orientations, 3 SFs and a single contrast, so
    panels built from it cannot be compared with panel H.

    orientation : 'average' collapses the orientation axis by MEAN over all 72 orientations —
        nothing is selected. Pass an integer array ``ref`` instead to read one orientation index
        per neuron (e.g. a preferred orientation determined elsewhere); selecting an orientation
        separately in each state biases any between-state comparison and should be avoided.

    Returns ``(R, sfs)`` with R of shape ``[n_sf, N_neurons]`` over the non-zero SFs, and ``sfs``
    in cycles per image.
    """
    import pickle
    import numpy as np
    path = cfg.results_dir / cfg.ARCHITECTURE_NAME / 'grating_replay' / f'grating_mean_{state}.pkl'
    d = pickle.load(open(path, 'rb'))
    k = list(d[cfg.FILE_IDS[0]].keys())
    oris = sorted({x[0] for x in k})
    sfs = sorted({x[1] for x in k if x[1] > 0})
    mc = max(x[2] for x in k)
    per = [np.array([[d[f][(o, sf, mc)] for sf in sfs] for o in oris]) for f in cfg.FILE_IDS]
    A = np.concatenate(per, axis=-1)                       # [ori, sf, N]
    if orientation == 'average':
        return A.mean(0), np.array(sfs)
    idx = np.arange(A.shape[-1])
    return A[np.asarray(ref, int), :, idx].T, np.array(sfs)



def sf_gain_halves(R_lo, R_hi, sfs, eps=1e-3):
    """
    Per-neuron high-SF redistribution, using the WHOLE spatial-frequency curve.

    ``gain(sf) = clip(R_hi,0) / (clip(R_lo,0) + eps)`` — the same quantity panel H plots — is
    split at the median SF (which is itself excluded) and the low half is subtracted from the
    high half. A positive value means the behavioural manipulation raised gain more at high than
    at low spatial frequency.

    Replaces a two-point index taken at SF 3 and SF 20. That index reads only 2 of the 11
    available SFs, and on a non-monotonic gain curve the answer depends on which pair is chosen:
    horizontal eye position came out -0.075 (p=3e-13) at SF 3 vs 20, +0.089 (p=2e-11) at the
    extreme SFs, and non-significant on the full curve. Summaries that use every SF agree with
    each other; two-point ones do not.

    R_lo, R_hi : [n_sf, N] as returned by :func:`state_response_by_sf`.
    Returns [N] per-neuron values.
    """
    import numpy as np
    sfs = np.asarray(sfs, float)
    g = np.clip(R_hi, 0, None) / (np.clip(R_lo, 0, None) + eps)
    med = np.median(sfs)
    lo_m, hi_m = sfs < med, sfs > med           # the median SF itself is excluded
    return g[hi_m].mean(0) - g[lo_m].mean(0)


def _sf_gain_curve(R_lo, R_hi, eps=1e-3):
    """The per-neuron gain curve panel H plots: clip(R_hi,0) / (clip(R_lo,0) + eps), [n_sf, N]."""
    import numpy as np
    return np.clip(R_hi, 0, None) / (np.clip(R_lo, 0, None) + eps)


def sf_gain_slope(R_lo, R_hi, sfs, eps=1e-3):
    """
    Per-neuron slope of behavioural gain against log2(spatial frequency).

    An alternative summary to :func:`sf_gain_halves`, which averages the top five SFs against the
    bottom five and therefore dilutes a rise confined to the top of the range — seed 3's gain
    curve reaches 1.29 but scores only +0.070 on the halves split. The slope weights every one of
    the 11 non-zero SFs equally, so where in the range the rise sits does not change its weight.

    This is the same object the model-free thread already uses as its summary (the per-neuron
    slope of delta-weight against log SF), so it is not a new statistic for this analysis.

    R_lo, R_hi : [n_sf, N] as returned by :func:`state_response_by_sf`.
    Returns [N] per-neuron OLS slopes, in gain units per octave.
    """
    import numpy as np
    g = _sf_gain_curve(R_lo, R_hi, eps)
    x = np.log2(np.asarray(sfs, float))
    xc = x - x.mean()
    return (xc[:, None] * (g - g.mean(0, keepdims=True))).sum(0) / (xc ** 2).sum()


def sf_gain_spearman(R_lo, R_hi, sfs):
    """
    Per-neuron Spearman correlation between behavioural gain and spatial frequency.

    The most conservative of the SF-bias summaries: being rank-based it is insensitive both to how
    large the gain is and to the turnover at the highest SF (the twin's canonical curve peaks at
    0.200 cpd and falls at 0.267), so it tests only whether gain increases monotonically with
    spatial frequency. That makes it the natural check on whether a result depends on the
    magnitude of the rise or merely on its ordering.

    R_lo, R_hi : [n_sf, N] as returned by :func:`state_response_by_sf`.
    Returns [N] per-neuron rho in [-1, 1].
    """
    import numpy as np
    from scipy.stats import rankdata
    g = _sf_gain_curve(R_lo, R_hi)
    rx = rankdata(np.asarray(sfs, float))[:, None]
    rg = np.apply_along_axis(rankdata, 0, g)
    rxc = rx - rx.mean(0, keepdims=True)
    rgc = rg - rg.mean(0, keepdims=True)
    denom = np.sqrt((rxc ** 2).sum(0) * (rgc ** 2).sum(0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(denom > 0, (rxc * rgc).sum(0) / denom, np.nan)


def sf_gain_zone_delta(R_lo, R_hi, sfs, sf_pref, lo_frac=0.5, hi_frac=2.0, eps=1e-3):
    """
    Per-neuron gain ABOVE minus gain BELOW each neuron's own preferred spatial frequency.

    The panel-J statistic (adopted 2026-09-22). Zones are defined relative to the neuron's
    continuous preferred SF at the baseline state: below (< lo_frac*pref), at
    ([lo_frac, hi_frac]*pref), above (> hi_frac*pref). The statistic contrasts the two FLANKS.

    Why flank-to-flank rather than above-minus-at. The two flanks are matched in baseline drive --
    median 4.79 Hz above and 4.92 Hz below, against 8.69 Hz at the peak -- so contrasting them
    isolates spatial frequency. Referencing the peak instead confounds SF with response level, and
    the effect is visible in the same data: head roll, vertical and horizontal eye position all
    come out significant against the peak zone and null against either flank contrast.

    Relation to :func:`sf_gain_halves`, which splits at the median TESTED SF (8 cycles/image, the
    same cut for every neuron): the two agree on five of six behaviours, differing only on
    horizontal eye position (-0.031 vs +0.012, marginal either way). They answer different
    questions -- the absolute cut asks whether gain rose at high stimulus SF, this one asks whether
    it rose above each neuron's own preference. `sf_gain_halves` is retained as the absolute-cut
    robustness check.

    This is the orientation-AVERAGED counterpart of :func:`gain_by_sf_zone`, which computes the
    same zones along each neuron's preferred-ORIENTATION curve. They are not interchangeable: the
    H/I/J family averages over orientation precisely to avoid selecting an orientation separately
    in the two states being compared, which biases any between-state comparison (see
    :func:`state_response_by_sf`).

    R_lo, R_hi : [n_sf, N] as returned by :func:`state_response_by_sf`.
    sf_pref    : [N] continuous preferred SF per neuron, in the SAME units as `sfs`.
    Returns [N], NaN where a neuron's preference leaves it without one of the two flanks
    (6 of 148 band-pass neurons in the canonical replay).
    """
    import numpy as np
    g = _sf_gain_curve(R_lo, R_hi, eps)
    sfs = np.asarray(sfs, float)
    sp = np.asarray(sf_pref, float)
    N = g.shape[1]
    out = np.full(N, np.nan)
    for ni in range(N):
        if not np.isfinite(sp[ni]) or sp[ni] <= 0:
            continue
        bl = sfs < lo_frac * sp[ni]
        ab = sfs > hi_frac * sp[ni]
        if bl.sum() and ab.sum():
            out[ni] = np.nanmean(g[ab, ni]) - np.nanmean(g[bl, ni])
    return out
