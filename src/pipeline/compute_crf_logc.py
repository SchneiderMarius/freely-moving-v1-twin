"""Contrast-response exponent from a grating replay, with the grid read from the pickle itself.

Input:  results/{ARCH}/grating_replay/grating_mean_{state}{suffix}.pkl
Output: cfg.tuning_dir/crf_fit_{state}{suffix}.pkl  (n, c50, R_max, R_base, fit R2; additive; never
        touches tuning_all_states.pkl)

Why a separate script: pipeline/compute_tuning.py hard-codes the 72-orientation / linear-contrast grid
and globs every grating_mean_*.pkl into tuning_all_states.pkl, so pointing it at the log-contrast
replay would fit against the wrong contrasts and overwrite the canonical file.

Method, identical to pipeline/compute_tuning.py:
  best SF   = argmax over non-zero SFs of the orientation-averaged response at the highest contrast
  pref ori  = argmax over directions at that SF, highest contrast
  CRF       = response at (pref ori, best SF) across all contrasts
  fit       = fit_contrast_naka_rushton (hyperbolic ratio, Atallah 2012), unchanged bounds
Inclusion and test as Figure 2: load_neuron_mask() & bandpass (from tuning_all_states, the
canonical linear-grid state), BW vs NW Mann-Whitney U.

  python pipeline/compute_crf_logc.py                      # log-contrast replay (suffix _logC)
  python pipeline/compute_crf_logc.py --suffix ""          # linear replay: must reproduce stored crf_n
"""
import os
import sys
import pickle
import argparse

import numpy as np
from scipy.stats import mannwhitneyu

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root); sys.path.insert(0, os.path.join(_root, 'src'))
from src.config import cfg
from src.plot_utils import load_neuron_mask
from analysis_tuning import fit_contrast_naka_rushton, naka_rushton



def main():
    p = argparse.ArgumentParser()
    p.add_argument('--state', default='speed_stationary')
    p.add_argument('--suffix', default='_logC')
    args = p.parse_args()

    src = cfg.grating_dir / f'grating_mean_{args.state}{args.suffix}.pkl'
    G = pickle.load(open(src, 'rb'))
    TUN = pickle.load(open(cfg.tuning_dir / 'tuning_all_states.pkl', 'rb'))
    file_ids = list(TUN['file_ids'])

    keys = list(G[file_ids[0]].keys())
    oris = np.array(sorted({float(k[0]) for k in keys}))
    sfs = np.array(sorted({float(k[1]) for k in keys}))
    cons = np.array(sorted({float(k[2]) for k in keys}))
    nz = np.where(sfs > 0)[0]
    print(f'{src.name}: {len(oris)} directions x {len(sfs)} SFs x {len(cons)} contrasts '
          f'= {len(keys)} conditions/mouse')
    print('contrasts:', ' '.join(f'{c:.4g}' for c in cons))

    R_list = []
    for fid in file_ids:
        d = G[fid]; N = next(iter(d.values())).shape[0]
        A = np.full((len(oris), len(sfs), len(cons), N), np.nan)
        o2i = {o: i for i, o in enumerate(oris)}; s2i = {s: i for i, s in enumerate(sfs)}
        c2i = {c: i for i, c in enumerate(cons)}
        for (o, s, c), v in d.items():
            A[o2i[float(o)], s2i[float(s)], c2i[float(c)]] = v
        assert np.isfinite(A).all(), f'{fid}: missing conditions'
        R_list.append(A)
    R = np.concatenate(R_list, axis=-1); N = R.shape[-1]

    best_sf = R[:, nz, -1, :].mean(axis=0).argmax(axis=0)
    pref_ori = np.array([R[:, nz[best_sf[n]], -1, n].argmax() for n in range(N)])

    crf_n = np.full(N, np.nan); crf_c50 = np.full(N, np.nan); crf_ok = np.zeros(N, bool)
    crf_rmax = np.full(N, np.nan); crf_base = np.full(N, np.nan); crf_r2 = np.full(N, np.nan)
    for n in range(N):
        y = R[pref_ori[n], nz[best_sf[n]], :, n]
        f = fit_contrast_naka_rushton(cons, y)
        if f['success']:
            crf_n[n], crf_c50[n], crf_ok[n] = f['exponent_n'], f['c50'], True
            crf_rmax[n], crf_base[n] = f['r_max'], f['r_baseline']
            yhat = naka_rushton(cons, f['r_max'], f['c50'], f['exponent_n'], f['r_baseline'])
            crf_r2[n] = 1 - np.sum((y - yhat) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    at_bound = crf_ok & ((crf_n <= 0.5 + 1e-3) | (crf_n >= 10 - 1e-3))

    ss = TUN['metrics'][args.state]
    ei = np.array(TUN['cell_type'])
    good, _ = load_neuron_mask(verbose=False)
    bandpass = (good & np.asarray(ss['sf_ok'], bool) & ~np.asarray(ss['sf_is_lp'], bool)
                & (np.asarray(ss['lp_ratio'], float) < cfg.LP_THRESHOLD))

    print(f'\nfits ok {int(crf_ok[good].sum())}/{int(good.sum())}   '
          f'pinned at n bounds {int(at_bound[good].sum())}/{int(good.sum())}')
    for lab, m in (('good', good), ('good & bandpass', bandpass)):
        a = crf_n[(ei == 1) & m & crf_ok]; b = crf_n[(ei == 0) & m & crf_ok]
        print(f'  {lab:16s} BW median n {np.median(a):.3f} (n={a.size})   '
              f'NW median n {np.median(b):.3f} (n={b.size})   '
              f'Mann-Whitney p={mannwhitneyu(a, b).pvalue:.4g}')

    if args.suffix == '':
        stored = np.asarray(ss['crf_n'], float)
        both = np.isfinite(stored) & np.isfinite(crf_n)
        print(f'\nreproduction vs stored crf_n: max |diff| = {np.abs(stored[both] - crf_n[both]).max():.3g} '
              f'over {int(both.sum())} neurons; finite-mask mismatch = '
              f'{int((np.isfinite(stored) != np.isfinite(crf_n)).sum())}')

    # crf_fit_*: full fit (r_max and r_baseline in counts per DT bin, like the replay). Supersedes the earlier
    # crf_* files, which stored only n / c50; those are kept, not overwritten.
    out = cfg.tuning_dir / f'crf_fit_{args.state}{args.suffix or "_linear"}.pkl'
    if not out.exists():
        pickle.dump(dict(crf_n=crf_n, crf_c50=crf_c50, crf_ok=crf_ok, at_bound=at_bound,
                         crf_rmax=crf_rmax, crf_base=crf_base, crf_r2=crf_r2, units='counts per DT bin',
                         pref_ori_deg=oris[pref_ori], best_sf=sfs[nz][best_sf],
                         oris=oris, sfs=sfs, contrasts=cons, source=str(src)), open(out, 'wb'))
        print('saved ->', out)
    else:
        print('exists, not overwritten ->', out)



if __name__ == "__main__":
    main()
