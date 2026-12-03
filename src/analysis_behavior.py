"""Behavioral-modulation analysis loader for Figure 3 (+ its SI).

Single source of truth for the per-neuron behavioral-modulation arrays the figure panels consume,
in ONE consistent neuron order and the canonical paper variable order. Reuses precomputed results
(`behavior_grid_results.pkl` dense behavior sweep + `behavioral_tuning_metrics.pkl` permutation
significance / cell-type masks); no model recomputation.

Neuron-ordering note: both the grid and `behavioral_tuning_metrics.pkl` use the dict insertion order
`list(results[bv][z0].keys())` (070921, 110421, 101521) — NOT sorted — so this loader uses the same
order; SIG / MONO / PEAK / bw_mask / nw_mask align to the grid curves without reindexing (asserted via
a reconstruction of the pkl `MI_signed`).

Canonical modulation index = the Figure-3B CONTRAST form: MI = (R@z+2 - R@z-2)/(|R@z+2|+|R@z-2|),
bounded [-1, 1]. Tuning-shape classification splits each curve at the neutral clamp (z=0) into left- and
right-arm slopes (dResponse/dz, normalized by |mean rate|): (+,+) monotonic-increasing, (-,-) monotonic-
decreasing, (-,+) U-shaped/center-min, (+,-) inverted-U/center-max.
"""
import pickle
import numpy as np
from scipy.stats import pearsonr

BVARS_CANON = ['speed', 'eyerad', 'pitch', 'roll', 'phi', 'th']
BVAR_LABELS = {'speed': 'Speed', 'eyerad': 'Pupil', 'pitch': 'Head pitch',
               'roll': 'Head roll', 'phi': 'Eye vert.', 'th': 'Eye horiz.'}
SHAPE_CATS = ['mono_inc', 'mono_dec', 'U_min', 'invU_max']
SHAPE_LABELS = {'mono_inc': 'monotonic ↑', 'mono_dec': 'monotonic ↓',
                'U_min': 'U (center-min)', 'invU_max': 'inv-U (center-max)'}


def load_behavior_modulation(cfg):
    """Return a dict of aligned per-neuron behavioral-modulation arrays (canonical order).

    Keys: z (n_z,), bvars (6 canonical), labels (6), R_hz [6,n_z,N], MI [6,N] (contrast index),
    SIG/MONO/PEAK/MD [6,N], bw/nw (N,) bool, sL/sR [6,N] (arm slopes), shape [6,N] (category str),
    N, iSPD, iPUP.
    """
    gdir = cfg.grating_dir
    with open(gdir / 'behavior_grid_results.pkl', 'rb') as f:
        grid = pickle.load(f)
    res = grid['results']; z = np.array(grid['z_steps']); gkeys = list(grid['behav_keys'])
    fids = list(res[gkeys[0]][float(z[0])].keys())          # insertion order (matches pkl)
    npf = {fd: len(res[gkeys[0]][float(z[0])][fd]) for fd in fids}; N = sum(npf.values())
    # build [6, n_z, N] counts/bin in CANONICAL order, then -> Hz
    R = np.zeros((6, len(z), N))
    for k, bv in enumerate(BVARS_CANON):
        for zi, zz in enumerate(z):
            off = 0; zd = res[bv].get(float(zz), {})
            for fd in fids:
                R[k, zi, off:off + npf[fd]] = zd.get(fd, np.zeros(npf[fd])); off += npf[fd]
    R_hz = R * (1000.0 / 48.0) if R.max() < 10 else R

    pkl = pickle.load(open(gdir / 'behavioral_tuning_metrics.pkl', 'rb'))
    pb = list(pkl['bvars']); oi = [pb.index(v) for v in BVARS_CANON]
    SIG = pkl['SIG'][oi]; MONO = pkl['MONO'][oi]; PEAK = pkl['PEAK'][oi]; MD = pkl['MD'][oi]
    bw = pkl['bw_mask'].astype(bool); nw = pkl['nw_mask'].astype(bool)
    MIsig_pkl = pkl['MI_signed'][oi]

    # sanity: reconstruct pkl MI_signed = (R@+1.5 - R@-1.5)/|R@0| -> must match (validates alignment)
    zc = int(np.where(np.isclose(z, 0))[0][0])
    p10 = int(np.argmin(np.abs(z + 1.5))); p90 = int(np.argmin(np.abs(z - 1.5)))
    recon = (R_hz[:, p90, :] - R_hz[:, p10, :]) / (np.abs(R_hz[:, zc, :]) + 1e-8)
    sanity = np.array([pearsonr(recon[k], MIsig_pkl[k])[0] for k in range(6)])
    assert sanity.min() > 0.999, f'behavior loader: neuron-ordering mismatch (corr {sanity})'

    # canonical Figure-3B contrast MI
    hi = int(np.argmin(np.abs(z - 2.0))); lo = int(np.argmin(np.abs(z + 2.0)))
    MI = (R_hz[:, hi, :] - R_hz[:, lo, :]) / (np.abs(R_hz[:, hi, :]) + np.abs(R_hz[:, lo, :]) + 1e-6)

    # arm slopes (dResponse/dz, normalized by |mean|) + shape category
    zL, zR = z[:zc + 1], z[zc:]
    sL = np.full((6, N), np.nan); sR = np.full((6, N), np.nan)
    shape = np.empty((6, N), dtype=object)
    for k in range(6):
        for ni in range(N):
            c = R_hz[k, :, ni]; m = abs(c.mean()) + 1e-6
            a = np.polyfit(zL, c[:zc + 1], 1)[0] / m; b = np.polyfit(zR, c[zc:], 1)[0] / m
            sL[k, ni] = a; sR[k, ni] = b
            shape[k, ni] = ('mono_inc' if a > 0 and b > 0 else 'mono_dec' if a < 0 and b < 0
                            else 'U_min' if a < 0 and b > 0 else 'invU_max')
    return dict(z=z, bvars=BVARS_CANON, labels=[BVAR_LABELS[v] for v in BVARS_CANON],
                R_hz=R_hz, MI=MI, SIG=SIG, MONO=MONO, PEAK=PEAK, MD=MD, bw=bw, nw=nw,
                sL=sL, sR=sR, shape=shape, N=N, iSPD=0, iPUP=1)


def shape_fractions(shape, SIG):
    """[6,N] category + [6,N] SIG bool -> [6,4] fraction of significant neurons per SHAPE_CATS."""
    frac = np.zeros((shape.shape[0], 4))
    for k in range(shape.shape[0]):
        ns = max(int(SIG[k].sum()), 1)
        for j, cc in enumerate(SHAPE_CATS):
            frac[k, j] = ((SIG[k]) & (shape[k] == cc)).sum() / ns
    return frac
