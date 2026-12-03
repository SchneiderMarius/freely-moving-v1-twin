"""Fig-3 reframe test #2 — how much REAL behavioural data supports the tuning curves at the
extreme clamps? The Fig-3 grid clamps each behaviour to z = +/-2 SD, but if the animal almost never
occupied |z| > 1.5 the model is EXTRAPOLATING there, and any up-turn at the ends (which is what
creates the "U" classification) may be unconstrained rather than real tuning.

Computes, per behaviour and per mouse, the fraction of real training timepoints beyond each |z|
threshold, using the SAME z-score statistics that defined the clamps
(clamp_values.pkl -> zscore_stats: pooled mean/std per behaviour), and reports the raw-unit value
that z = +/-2 corresponds to. Read-only.
"""
import os, sys, json, pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from src.config import cfg
from src.plot_utils import figure_style, _cm, save_panel, BEHAV_COLORS
from src.analysis_behavior import BVARS_CANON, BVAR_LABELS
figure_style(7)

ARCH = cfg.ARCHITECTURE_NAME
# Paths come from cfg so this runs on any machine. On a machine where the raw segment data is not
# under cfg.data_root (e.g. a laptop that only syncs results/), point V1TWIN_DATA_ROOT at a local
# copy -- src/config.py reads that override.
CLAMP = cfg.behav_dist_dir / 'clamp_values.pkl'
OUT = Path(_root) / 'figures' / ARCH / 'explore' / 'fig3_shape_reframe'; OUT.mkdir(parents=True, exist_ok=True)
FIDS = list(cfg.FILE_IDS)
UNITS = {'speed': 'cm/s', 'eyerad': 'px', 'pitch': 'deg', 'roll': 'deg', 'phi': 'deg', 'th': 'deg'}

cd = pickle.load(open(CLAMP, 'rb'))
zs = cd['zscore_stats']
print('clamp convention:', cd.get('convention'))
print('z-score stats (pooled) used to define the clamps:')
for v in BVARS_CANON:
    print(f'   {v:7s} mean={zs[v]["mean"]:+9.3f}  std={zs[v]["std"]:8.3f}  ->  '
          f'z=+2 is {zs[v]["mean"]+2*zs[v]["std"]:+9.2f} {UNITS[v]}, '
          f'z=-2 is {zs[v]["mean"]-2*zs[v]["std"]:+9.2f} {UNITS[v]}')


def load_all(fid, var):
    """concatenate train+test segments for one mouse/behaviour (the full recorded distribution)."""
    ch = []
    for split in ('train', 'test'):
        for s in range(64):
            p = cfg.segment_dir(fid, 10) / f'{split}_{var}_seg_{s}.npy'
            if p.exists():
                ch.append(np.load(str(p)).ravel())
    return np.concatenate(ch) if ch else None


THR = [1.0, 1.5, 2.0]
occ = {}
print('\n================= OCCUPANCY BEYOND EACH |z| THRESHOLD (real recorded behaviour) =================')
print(f'{"behavior":11s} {"mouse":8s} ' + '  '.join(f'|z|>{t}' for t in THR) + '     n_finite')
Z = {v: [] for v in BVARS_CANON}
for v in BVARS_CANON:
    for fid in FIDS:
        x = load_all(fid, v)
        if x is None:
            continue
        zv = (x - zs[v]['mean']) / zs[v]['std']
        zv = zv[np.isfinite(zv)]
        Z[v].append(zv)
        fr = [float(np.mean(np.abs(zv) > t)) for t in THR]
        occ[f'{v}|{fid}'] = fr
        print(f'{BVAR_LABELS[v]:11s} {fid[:6]:8s} ' + '  '.join(f'{100*f:6.2f}%' for f in fr) + f'   {zv.size}')
    zall = np.concatenate(Z[v])
    Z[v] = zall
    fr = [float(np.mean(np.abs(zall) > t)) for t in THR]
    occ[f'{v}|POOLED'] = fr
    print(f'{BVAR_LABELS[v]:11s} {"POOLED":8s} ' + '  '.join(f'{100*f:6.2f}%' for f in fr) +
          f'   {zall.size}   <-- pooled')

print('\n================= SUMMARY: support at the clamp extremes =================')
for v in BVARS_CANON:
    p2 = occ[f'{v}|POOLED'][2] * 100; p15 = occ[f'{v}|POOLED'][1] * 100
    flag = 'SPARSE — extrapolation risk' if p2 < 1.0 else ('thin' if p2 < 3.0 else 'ok')
    print(f'  {BVAR_LABELS[v]:11s} |z|>2: {p2:5.2f}%   |z|>1.5: {p15:5.2f}%   {flag}')

# ---- panel: z-distribution per behaviour with clamp positions marked ----
fig, axes = plt.subplots(2, 3, figsize=(11.5 * _cm, 6.6 * _cm), constrained_layout=True)
for k, (v, ax) in enumerate(zip(BVARS_CANON, axes.ravel())):
    zv = Z[v]
    ax.hist(np.clip(zv, -4, 4), bins=80, color=BEHAV_COLORS[v], alpha=0.75, density=True)
    for t, ls in ((2.0, '-'), (1.5, '--')):
        ax.axvline(t, color='k', lw=0.7, ls=ls); ax.axvline(-t, color='k', lw=0.7, ls=ls)
    ax.set_yscale('log')
    ax.set_title(f'{BVAR_LABELS[v]}  |z|>2: {100*np.mean(np.abs(zv)>2):.2f}%', fontsize=6)
    ax.tick_params(labelsize=5)
    if k >= 3: ax.set_xlabel('behaviour z-score', fontsize=6)
    if k % 3 == 0: ax.set_ylabel('density (log)', fontsize=6)
    sns.despine(ax=ax)
fig.suptitle('recorded behavioural occupancy vs the Fig-3 clamps (solid = ±2 SD, dashed = ±1.5)', fontsize=7)
save_panel(fig, OUT, 'panel_behav_occupancy', close=False); plt.close(fig)

json.dump({'thresholds': THR, 'occupancy': occ,
           'zscore_stats': {v: {'mean': zs[v]['mean'], 'std': zs[v]['std']} for v in BVARS_CANON}},
          open(OUT / 'behav_occupancy_summary.json', 'w'), indent=2)
print(f'\nsaved panel + summary -> {OUT}')
