"""STEP 1 — speed×pupil covariation diagnostic (candidate SI panels).
Quantifies how running speed and pupil radius (eyerad) co-vary in the REAL recordings, per mouse
and pooled: 2D density, Pearson + Spearman (with p), and 4-corner occupancy fractions.

REQUIRES the per-timepoint behavioral segment arrays:
  {cfg.data_root}/mouse-data-{seg}-segment-split-70-30-48ms/{file_id}/{train,test}_{speed,eyerad}_seg_{i}.npy
and clamp_values.pkl (for the P10/P90 eyerad thresholds + speed stationary/running raw mapping).
These live on the Ubuntu data box; if absent the script prints WHAT is missing and exits 2 without
fabricating anything. Run on the machine where data/Niell_dataset segments + behav_dist exist.

Outputs (matching figure style via plot_utils.figure_style/save_panel):
  figures/<ARCH>/explore/dissociation_baseline/covary_speed_pupil_2dhist.{pdf,jpg}
  figures/<ARCH>/explore/dissociation_baseline/covary_corner_occupancy.{pdf,jpg}
  results/<ARCH>/dissociation/covariation_speed_pupil.json
"""
import os, sys, json, pickle
import numpy as np
from pathlib import Path
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from src.config import cfg

try:
    from scipy.stats import pearsonr, spearmanr
except Exception as e:
    print('scipy required:', e); sys.exit(2)

FIDS = list(cfg.FILE_IDS)
SEG_RANGE = range(0, 10)

def seg_dir(fid):
    # try the documented layout; fall back to cfg.segment_dir if present
    cand = Path(cfg.data_root) / 'mouse-data-10-segment-split-70-30-48ms' / fid
    if cand.is_dir():
        return cand
    if hasattr(cfg, 'segment_dir'):
        try:
            d = cfg.segment_dir(fid)
            if Path(d).is_dir():
                return Path(d)
        except Exception:
            pass
    return cand

def load_var(fid, var):
    d = seg_dir(fid); chunks = []
    for seg in SEG_RANGE:
        for split in ('train', 'test'):
            p = d / f'{split}_{var}_seg_{seg}.npy'
            if p.exists():
                chunks.append(np.load(str(p)).ravel())
    return np.concatenate(chunks) if chunks else None

# --- preflight: is the data here? ---
missing = [fid for fid in FIDS if load_var(fid, 'speed') is None or load_var(fid, 'eyerad') is None]
clamp_path = cfg.behav_dist_dir / 'clamp_values.pkl'
if missing or not clamp_path.exists():
    print('STEP-1 NOT RUN — required real-behavior data not present on this machine:')
    if missing:
        print('  missing speed/eyerad segments for:', missing, '(looked under', seg_dir(FIDS[0]).parent, ')')
    if not clamp_path.exists():
        print('  missing clamp_values.pkl at', clamp_path)
    print('Run on the Ubuntu data box (or after rclone-syncing the segments + behav_dist).')
    sys.exit(2)

# --- thresholds from clamp_values.pkl (same P10/P90 used by the eyerad clamps) ---
cd = pickle.load(open(clamp_path, 'rb'))
z = cd['zscore_stats']
def raw_from_z(var, zval): return zval * z[var]['std'] + z[var]['mean']
speed_idx = list(cd['behav_keys']).index('speed')
eyerad_idx = list(cd['behav_keys']).index('eyerad')
SPEED_STAT_Z = cd['states']['speed_stationary'][speed_idx]    # -0.5
SPEED_RUN_Z  = cd['states']['speed_running'][speed_idx]       # +1.0
EYE_P10 = cd['states']['eyerad_P10'][eyerad_idx]
EYE_P90 = cd['states']['eyerad_P90'][eyerad_idx]
speed_thr_raw = raw_from_z('speed', 0.5 * (SPEED_STAT_Z + SPEED_RUN_Z))   # midpoint stat/run
# pupil low/high thresholds = raw P10/P90 eyerad (consistent with the clamps)
pupil_p10_raw = raw_from_z('eyerad', EYE_P10)
pupil_p90_raw = raw_from_z('eyerad', EYE_P90)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.plot_utils import figure_style, _cm, save_panel
figure_style(7)

OUTfig = Path('figures') / cfg.ARCHITECTURE_NAME / 'explore' / 'dissociation_baseline'
OUTfig.mkdir(parents=True, exist_ok=True)
OUTres = Path('results') / cfg.ARCHITECTURE_NAME / 'dissociation'
OUTres.mkdir(parents=True, exist_ok=True)

res = {'thresholds': {'speed_stationary_running_midpoint_cms': float(speed_thr_raw),
                      'pupil_low_P10_raw': float(pupil_p10_raw), 'pupil_high_P90_raw': float(pupil_p90_raw),
                      'corner_def': 'stationary = speed < midpoint(stat,run); running = speed >= midpoint; '
                                    'low pupil = eyerad <= P10; high pupil = eyerad >= P90'},
       'per_mouse': {}, 'pooled': {}}
pool_s, pool_e = [], []
fig1, axes = plt.subplots(1, len(FIDS) + 1, figsize=((len(FIDS) + 1) * 3.4 * _cm, 3.4 * _cm),
                          constrained_layout=True)
for ax, fid in zip(axes[:-1], FIDS):
    s = load_var(fid, 'speed'); e = load_var(fid, 'eyerad')
    m = np.isfinite(s) & np.isfinite(e)
    s, e = s[m], e[m]; pool_s.append(s); pool_e.append(e)
    rp, pp = pearsonr(s, e); rs, ps = spearmanr(s, e)
    def corner_fracs(s, e):
        stat = s < speed_thr_raw; run = ~stat
        lo = e <= pupil_p10_raw; hi = e >= pupil_p90_raw
        T = len(s)
        return {'low_pupil_stationary': float((lo & stat).mean()),
                'low_pupil_running':   float((lo & run).mean()),
                'high_pupil_stationary': float((hi & stat).mean()),
                'high_pupil_running':  float((hi & run).mean()),
                'n_timepoints': int(T)}
    res['per_mouse'][fid] = {'pearson_r': float(rp), 'pearson_p': float(pp),
                             'spearman_r': float(rs), 'spearman_p': float(ps),
                             'corners': corner_fracs(s, e)}
    ax.hist2d(s, e, bins=40, cmap='magma')
    ax.set_title(f'{fid}\nr={rp:.2f} ρ={rs:.2f}', fontsize=6)
    ax.set_xlabel('speed [cm/s]', fontsize=7); ax.set_ylabel('eyerad [px]', fontsize=7)
ps_all = np.concatenate(pool_s); pe_all = np.concatenate(pool_e)
rp, pp = pearsonr(ps_all, pe_all); rs, ps = spearmanr(ps_all, pe_all)
stat = ps_all < speed_thr_raw; run = ~stat; lo = pe_all <= pupil_p10_raw; hi = pe_all >= pupil_p90_raw
res['pooled'] = {'pearson_r': float(rp), 'pearson_p': float(pp), 'spearman_r': float(rs), 'spearman_p': float(ps),
                 'corners': {'low_pupil_stationary': float((lo & stat).mean()),
                             'low_pupil_running': float((lo & run).mean()),
                             'high_pupil_stationary': float((hi & stat).mean()),
                             'high_pupil_running': float((hi & run).mean()),
                             'n_timepoints': int(len(ps_all))}}
axes[-1].hist2d(ps_all, pe_all, bins=40, cmap='magma')
axes[-1].set_title(f'pooled\nr={rp:.2f} ρ={rs:.2f}', fontsize=6)
axes[-1].set_xlabel('speed [cm/s]', fontsize=7); axes[-1].set_ylabel('eyerad [px]', fontsize=7)
save_panel(fig1, OUTfig, 'covary_speed_pupil_2dhist', close=True)

# corner occupancy bar (pooled)
fig2, ax = plt.subplots(figsize=(5 * _cm, 3.4 * _cm), constrained_layout=True)
c = res['pooled']['corners']
labels = ['lo-pup\nstat', 'lo-pup\nrun', 'hi-pup\nstat', 'hi-pup\nrun']
vals = [c['low_pupil_stationary'], c['low_pupil_running'], c['high_pupil_stationary'], c['high_pupil_running']]
# Colours from plot_utils so speed/pupil match every other figure.
from src.plot_utils import COL_STATIONARY, COL_LOCOMOTION, BEHAV_COLORS
ax.bar(range(4), [100 * v for v in vals],
       color=[COL_STATIONARY, COL_LOCOMOTION, BEHAV_COLORS['eyerad'], '#B0413E'])
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6); ax.set_ylabel('% of timepoints', fontsize=7)
ax.set_title('Corner occupancy (pooled)', fontsize=7)
import seaborn as sns; sns.despine(ax=ax)
save_panel(fig2, OUTfig, 'covary_corner_occupancy', close=True)

json.dump(res, open(OUTres / 'covariation_speed_pupil.json', 'w'), indent=2)
print('STEP-1 done. wrote', OUTres / 'covariation_speed_pupil.json')
print('pooled Pearson r=%.4f p=%.2e  Spearman r=%.4f p=%.2e' % (rp, pp, rs, ps))
print('pooled corners %% :', {k: round(100 * v, 3) for k, v in res['pooled']['corners'].items() if k != 'n_timepoints'})
