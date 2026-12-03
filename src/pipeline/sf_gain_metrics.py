"""Panels H, I and J as one metric family, from the matched-clamp replays.

H, I and J are three summaries of the same object: the gain-vs-SF curve produced by moving one
behavioural variable from its P10 to its P90. H shows that curve for locomotion; I asks whether the
overall gain level is locomotion-specific; J asks whether the high-SF-weighted part is. Computing
them the same way is the point of this script.

Per behaviour b, from its low/high matched clamp states, at max contrast, on the 11 non-zero SFs
(SF=0 is in the replay for band-pass classification but is not a spatial frequency condition):

    gain_n(SF) = clip(R_hi,0) / (clip(R_lo,0) + 1e-3)        per neuron n

    H        the median gain curve over band-pass neurons
    I        median over ALL included neurons of the firing-rate change in Hz  (published
             definition, primary), plus the mean of the gain curve across SFs (secondary)
    J        split the 11 SFs at the median (8 cpd, excluded): low {1,2,3,4,6}, high {12,16,20,24,32}
             J_diff   per neuron mean(gain[high]) - mean(gain[low])   -> median, CI, Wilcoxon
             J_ratio  ratio of the median curve's halves              -> bootstrap CI over neurons
             J_end    median curve[-1] - curve[0]  (the published H Delta, for continuity)

Orientation conventions, all three reported because the published J recomputes the preferred
orientation separately at each state, so it can read the two conditions at different orientations:
    avg         average over the 36 orientations                     (H's convention)
    pref_ref    preferred orientation fixed per neuron at the baseline state, applied everywhere
    pref_state  argmax recomputed at each state                      (published J's convention)

Two clamp sets share this file so that H, I and J have exactly ONE definition between them --
forking the script is how the published H and J ended up on incompatible replays in the first
place. The set is chosen with --set; everything downstream of the state names is identical.

    matched (default)  grating_replay_m36_*  {var}_P10m/_P90m, percentile-matched, plus the two
                       published continuity states; all three orientation conventions.
                       -> hij_matched.json
    z1                 grating_replay_z1_*   {var}_Zlo/_Zhi, median +-1z, no continuity pair;
                       orientation-averaged only. speed_Zlo is raw -1.81 cm/s, BELOW the data
                       minimum of 0 -- extrapolated, and every locomotion number from this set
                       carries that caveat. -> hij_zmatched.json

Canonical's two continuity states come from its existing dense replay, subsampled to the same
orientations and contrast (matched set only; z1 has no such states).

    python pipeline/sf_gain_metrics.py                        # matched, all models found
    python pipeline/sf_gain_metrics.py canonical              # matched, a subset by tag
    python pipeline/sf_gain_metrics.py --set z1               # z-matched, all models found
    python pipeline/sf_gain_metrics.py --set z1 canonical     # z-matched, a subset by tag
"""
import os
import sys
import json
import pickle

import numpy as np
from scipy.stats import wilcoxon

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root); sys.path.insert(0, os.path.join(_root, 'src'))
from config import cfg
from plot_utils import load_neuron_mask
from analysis_tuning import sf_gain_slope, sf_gain_spearman, sf_gain_zone_delta



def main():
    EPS_G, NBOOT = 1e-3, 5000
    RNG = np.random.default_rng(0)
    # The alternative SF-bias summaries draw from their OWN stream. RNG is one global generator
    # consumed sequentially, so anything new that samples from it shifts every bootstrap CI computed
    # afterwards -- adding these metrics moved canonical's I_dHz_ci and J_ratio_ci even though no
    # point estimate changed. A separate generator keeps the pre-existing numbers reproducible.
    RNG_ALT = np.random.default_rng(20260922)
    # Orientation sampling is per-set: the m36/z1 replays are on a 10-deg grid, the published
    # per-model replays on a 30-deg grid. Canonical's dense replay (5 deg) subsamples to either.

    # The six behaviours, in dataloader order, as (label, config key). The suffixes differ per set;
    # nothing else does.
    BEH = [('loco', 'speed'), ('pupil', 'eyerad'), ('pitch', 'pitch'),
           ('roll', 'roll'), ('eyeV', 'phi'), ('eyeH', 'th')]

    SETS = {
        'matched': dict(prefix='grating_replay_m36_', lo='_P10m', hi='_P90m',
                        baseline='speed_P10m', out='hij_matched.json',
                        modes=('avg', 'pref_ref', 'pref_state'), ori_step=10,
                        # published-style locomotion contrast, for continuity with the existing panel H
                        pair_pub=('loco_pub', 'speed_stationary', 'speed_running')),
        'z1':      dict(prefix='grating_replay_z1_', lo='_Zlo', hi='_Zhi',
                        baseline='speed_Zlo', out='hij_zmatched.json',
                        modes=('avg',), ori_step=10,
                        pair_pub=None),
        # Equal-drive sets: every behaviour anchored at its own P10 and swept the SAME distance in z,
        # because the published clamps give locomotion the SMALLEST swing of the six (1.500z against
        # head pitch's 2.573z). eqz15 matches everyone DOWN to locomotion's current swing; eqz26
        # matches everyone UP to head pitch's, giving locomotion 1.7x its current drive.
        'eqz15':   dict(prefix='grating_replay_eqz15_', lo='_Elo', hi='_Ehi',
                        baseline='speed_Elo', out='hij_eqz15.json',
                        modes=('avg',), ori_step=30, pair_pub=None),
        'eqz26':   dict(prefix='grating_replay_eqz26_', lo='_Elo', hi='_Ehi',
                        baseline='speed_Elo', out='hij_eqz26.json',
                        modes=('avg',), ori_step=30, pair_pub=None),
        # The convention the FIGURES use. Seed robustness belongs here, not under matched/z1: that
        # question needs only the same clamps across models, and asking it in the figure's own units
        # makes the answer directly comparable to panel J. The replays already exist on disk
        # (grating_replay_pct_*, 30-deg grid, max contrast), so this set needs no GPU.
        # The 10 fresh seeds trained from v1twin_public, replayed on the EXTENDED SF grid under
        # the same equal-drive clamps as Figure 4. Truncated at 32 cycles/image (0.267 cpd) so the
        # SI shares panel H's axis; 38.4 cyc/img is 96% of Nyquist and is measured but not shown.
        # Layout is nested (grating_replay_ext/<tag>) rather than prefixed, which pathlib handles.
        'ext':     dict(prefix='grating_replay_ext/', lo='_Elo', hi='_Ehi',
                        baseline='speed_Elo', out='hij_ext.json',
                        modes=('avg',), ori_step=5, pair_pub=None, sf_max=32,
                        bp_state='speed_Elo'),
        # All six behaviours across the 10 retrained seeds + the 3 locomotion-shuffled controls,
        # on the coarse grid. Supplies the ACROSS-MODEL null for panels I and J: with a
        # deterministic model and n = 212, a Wilcoxon against zero flags shifts far smaller than
        # the spread the same variable shows across training runs.
        'seedspec': dict(prefix='grating_replay_eqz15_seeds/', lo='_Elo', hi='_Ehi',
                         baseline='speed_Elo', out='hij_seedspec.json',
                         modes=('avg',), ori_step=10, pair_pub=None,
                         bp_state='speed_Elo'),
        'published': dict(prefix='grating_replay_pct_', lo='_P10', hi='_P90',
                          baseline='speed_stationary', out='hij_published.json',
                          modes=('avg',), ori_step=30,
                          pair_loco=('loco', 'speed_stationary', 'speed_running'),
                          pair_pub=None),
    }

    _argv = [a for a in sys.argv[1:]]
    SET = 'matched'
    if '--set' in _argv:
        i = _argv.index('--set')
        SET = _argv[i + 1]
        del _argv[i:i + 2]
    if SET not in SETS:
        raise SystemExit(f'unknown --set {SET!r}; choose from {sorted(SETS)}')
    CFGS = SETS[SET]
    PREFIX, BASELINE_STATE = CFGS['prefix'], CFGS['baseline']
    MODES_RUN = CFGS['modes']
    ORI_STEP = CFGS['ori_step']
    PAIRS = [(lab, k + CFGS['lo'], k + CFGS['hi']) for lab, k in BEH]
    # The published set names locomotion's two states differently from the other five.
    if CFGS.get('pair_loco'):
        PAIRS = [CFGS['pair_loco']] + [p for p in PAIRS if p[0] != 'loco']
    PAIR_PUB = CFGS['pair_pub']

    good, _ = load_neuron_mask(verbose=False)
    good = np.asarray(good, bool)
    # Band-pass is defined at the set's own baseline state where one is declared, so the SI and
    # main panel H describe the SAME neurons. Existing sets keep 'speed_stationary' and are
    # therefore bit-unchanged.
    _BP_STATE = CFGS.get('bp_state', 'speed_stationary')
    T = pickle.load(open(cfg.tuning_dir / 'tuning_all_states.pkl', 'rb'))['metrics'][_BP_STATE]
    BP = (good & np.asarray(T['sf_ok'], bool) & ~np.asarray(T['sf_is_lp'], bool)
          & (np.asarray(T['lp_ratio'], float) < cfg.LP_THRESHOLD))
    RES = cfg.results_dir / cfg.ARCHITECTURE_NAME
    # continuous preferred SF at the baseline state, for the neuron-referenced zone metric
    SF_PREF = np.asarray(T['sf_pref'], float)
    print(f'set: {SET}   replays: {PREFIX}*   -> {CFGS["out"]}')
    print(f'orientation conventions: {", ".join(MODES_RUN)}')
    print(f'neurons: all={int(good.sum())}  band-pass={int(BP.sum())} (defined at {_BP_STATE})')


    def load_state(tag, state):
        """[N, n_ori, n_sf] responses at max contrast, non-zero SFs, on the 36-orientation grid."""
        p = RES / f'{PREFIX}{tag}' / f'grating_mean_{state}.pkl'
        if not p.exists() and tag == 'canonical' and SET in ('matched', 'published'):
            p = RES / 'grating_replay' / f'grating_mean_{state}.pkl'      # dense, subsample below
        if not p.exists():
            return None, None
        d = pickle.load(open(p, 'rb'))
        k0 = list(d[cfg.FILE_IDS[0]].keys())
        oris = [o for o in sorted({k[0] for k in k0}) if float(o) % ORI_STEP == 0]
        if 'N_ORI_SEEN' not in globals():
            globals()['N_ORI_SEEN'] = {}
        N_ORI_SEEN.setdefault(len(oris), []).append(f'{tag}/{state}')
        sfs = sorted({k[1] for k in k0 if k[1] > 0})
        # Sets replayed on the extended grid cap the axis here, so every downstream metric and the
        # SI curve stop where panel H stops.
        if CFGS.get('sf_max') is not None:
            sfs = [s for s in sfs if s <= CFGS['sf_max']]
        mc = max(k[2] for k in k0)
        per = []
        for fid in cfg.FILE_IDS:
            m = d[fid]
            a = np.array([[m[(o, sf, mc)] for sf in sfs] for o in oris])   # [n_ori, n_sf, N]
            per.append(np.moveaxis(a, 2, 0))                               # [N, n_ori, n_sf]
        return np.concatenate(per, 0), sfs


    def responses(A_lo, A_hi, mode, pref_ref):
        """Collapse the orientation axis under one convention -> (R_lo, R_hi) each [N, n_sf]."""
        if mode == 'avg':
            return A_lo.mean(1), A_hi.mean(1)
        N = A_lo.shape[0]
        idx = np.arange(N)
        if mode == 'pref_ref':
            p = pref_ref
            return A_lo[idx, p], A_hi[idx, p]
        if mode == 'pref_state':
            p_lo = A_lo.mean(2).argmax(1)
            p_hi = A_hi.mean(2).argmax(1)
            return A_lo[idx, p_lo], A_hi[idx, p_hi]
        raise ValueError(mode)


    def holm(p):
        order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
        for r, i in enumerate(order):
            run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
        return adj


    def summarise(A_lo, A_hi, sfs, mode, pref_ref):
        """All metrics for one behaviour under one orientation convention."""
        R_lo, R_hi = responses(A_lo, A_hi, mode, pref_ref)
        gain = np.clip(R_hi, 0, None) / (np.clip(R_lo, 0, None) + EPS_G)      # [N, n_sf]
        sfs = np.asarray(sfs, float)
        med_sf = np.median(sfs)
        lo_m, hi_m = sfs < med_sf, sfs > med_sf                                # median SF excluded

        G = gain[BP]
        G = G[np.isfinite(G).all(1)]
        curve = np.nanmedian(G, axis=0)

        # J_diff: per neuron, so it carries a CI and a paired test
        j_per = G[:, hi_m].mean(1) - G[:, lo_m].mean(1)
        bs = [np.median(j_per[RNG.integers(0, j_per.size, j_per.size)]) for _ in range(NBOOT)]

        # ---- alternative SF-bias summaries, reported ALONGSIDE J_diff, never instead of it ----------
        # The halves split averages the top five SFs against the bottom five, so a rise confined to
        # the top of the range is diluted. These three weight the curve differently; the conclusion
        # is reported as holding (or not) under all four, and the reference stays J_diff. Choosing
        # the most favourable one after seeing the results is the failure mode the exploration log
        # already records for post-hoc band selection.
        RT_lo, RT_hi = R_lo.T, R_hi.T                       # -> [n_sf, N] for the analysis_tuning API
        alt = {}
        for name, vals in (('slope',    sf_gain_slope(RT_lo, RT_hi, sfs)),
                           ('spearman', sf_gain_spearman(RT_lo, RT_hi, sfs)),
                           ('zone',     sf_gain_zone_delta(RT_lo, RT_hi, sfs, SF_PREF))):
            v = np.asarray(vals, float)[BP]
            v = v[np.isfinite(v)]
            if v.size < 3:
                alt[name] = dict(median=float('nan'), ci=[float('nan')] * 2,
                                 p=float('nan'), n=int(v.size))
                continue
            b = [np.median(v[RNG_ALT.integers(0, v.size, v.size)]) for _ in range(NBOOT)]
            alt[name] = dict(median=float(np.median(v)),
                             ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                             p=float(wilcoxon(v).pvalue), n=int(v.size))

        # J_ratio: ratio of the median curve's halves, bootstrapped by resampling neurons
        def ratio_of(mat):
            c = np.nanmedian(mat, axis=0)
            return float(c[hi_m].mean() / max(c[lo_m].mean(), 1e-9))
        r_bs = [ratio_of(G[RNG.integers(0, G.shape[0], G.shape[0])]) for _ in range(NBOOT)]

        # I: published definition, firing-rate change in Hz over ALL included neurons
        dhz = (R_hi.mean(1) - R_lo.mean(1)) / cfg.DT
        dhz = dhz[good][np.isfinite(dhz[good])]
        i_bs = [np.median(dhz[RNG.integers(0, dhz.size, dhz.size)]) for _ in range(NBOOT)]

        return dict(
            curve=[float(x) for x in curve], sfs_cpd=[float(s) / 120 for s in sfs],
            n_bandpass=int(G.shape[0]), n_all=int(dhz.size),
            I_dHz=float(np.median(dhz)), I_dHz_ci=[float(np.percentile(i_bs, 2.5)),
                                                   float(np.percentile(i_bs, 97.5))],
            I_meangain=float(np.nanmean(curve)),
            J_diff=float(np.median(j_per)), J_diff_ci=[float(np.percentile(bs, 2.5)),
                                                       float(np.percentile(bs, 97.5))],
            J_diff_p=float(wilcoxon(j_per).pvalue),
            J_ratio=ratio_of(G), J_ratio_ci=[float(np.percentile(r_bs, 2.5)),
                                             float(np.percentile(r_bs, 97.5))],
            J_end=float(curve[-1] - curve[0]),
            J_alt=alt,
            _j_per=j_per)


    def run_model(tag):
        A = {}
        for lab, lo, hi in PAIRS + ([PAIR_PUB] if PAIR_PUB else []):
            a_lo, sfs = load_state(tag, lo)
            a_hi, _ = load_state(tag, hi)
            if a_lo is None or a_hi is None:
                continue
            A[lab] = (a_lo, a_hi, sfs)
        if not A:
            return None

        ref_lo, _ = load_state(tag, BASELINE_STATE)
        pref_ref = ref_lo.mean(2).argmax(1) if ref_lo is not None else None

        out = {}
        for mode in MODES_RUN:
            if mode == 'pref_ref' and pref_ref is None:
                continue
            per_beh, jper = {}, {}
            for lab, (a_lo, a_hi, sfs) in A.items():
                s = summarise(a_lo, a_hi, sfs, mode, pref_ref)
                jper[lab] = s.pop('_j_per')
                per_beh[lab] = s
            # locomotion vs each other behaviour, paired on J_diff
            others = [l for l, _, _ in PAIRS if l != 'loco' and l in jper]
            if 'loco' in jper and others:
                n = min(len(jper['loco']), *(len(jper[o]) for o in others))
                praw = [wilcoxon(np.abs(jper['loco'][:n]) - np.abs(jper[o][:n]),
                                 alternative='greater').pvalue for o in others]
                padj = holm(np.array(praw))
                worst = int(np.argmax(padj))
                per_beh['_paired'] = dict(
                    vs={others[i]: float(padj[i]) for i in range(len(others))},
                    worst=others[worst], worst_p=float(padj[worst]))
                # Rank on the SIGNED ratio, not on |J_diff|: a behaviour that shifts gain toward
                # LOW SF (ratio < 1) is not evidence of a high-SF effect, and ranking on magnitude
                # would score it as if it were. Must match the report's convention.
                order = sorted([l for l, _, _ in PAIRS if l in per_beh],
                               key=lambda l: -per_beh[l]['J_ratio'])
                per_beh['_rank_of_loco'] = order.index('loco') + 1
            out[mode] = per_beh
        return out


    TAGS = _argv[0].split(',') if _argv else sorted(
        d.name.replace(PREFIX, '')
        for d in RES.glob(f'{PREFIX}*') if d.is_dir())
    # Canonical's replay lives in grating_replay/, not under PREFIX, so the glob never finds it.
    # It is the reference model for these sets, so add it explicitly.
    if not _argv and SET in ('matched', 'published') and 'canonical' not in TAGS:
        TAGS = ['canonical'] + TAGS
    print(f'models found: {len(TAGS)}\n')

    # Merge with what is already there: running this on a subset of tags must not discard models
    # computed earlier. Entries for the tags processed now are replaced.
    dst_existing = RES / CFGS['out']
    results = json.load(open(dst_existing)) if dst_existing.exists() else {}
    for tag in TAGS:
        r = run_model(tag)
        if r is None:
            print(f'{tag:26s} no usable replay'); continue
        results[tag] = r
        a = r.get('avg', {})
        if 'loco' in a:
            pr = a.get('_paired', {})
            print(f"{tag:26s} [avg] loco: I {a['loco']['I_dHz']:+6.3f} Hz  "
                  f"J_diff {a['loco']['J_diff']:+6.3f} {a['loco']['J_diff_ci']}  "
                  f"J_ratio {a['loco']['J_ratio']:5.2f}  rank {a.get('_rank_of_loco','-')}  "
                  f"worst-vs {pr.get('worst','-')} p={pr.get('worst_p', float('nan')):.2g}")

    dst = RES / CFGS['out']
    json.dump(results, open(dst, 'w'), indent=1)
    print(f'\nsaved -> {dst}   ({len(results)} models)')
    print('orientation subsample (ORI_STEP=%d): ' % ORI_STEP
          + '; '.join(f'{n} oris x{len(v)} states' for n, v in sorted(N_ORI_SEEN.items())))
    if len(N_ORI_SEEN) > 1:
        print('  WARNING: models were averaged over DIFFERENT numbers of orientations:')
        for n, v in sorted(N_ORI_SEEN.items()):
            print(f'    {n} oris <- {v[0]} ... ({len(v)} states)')



if __name__ == "__main__":
    main()
