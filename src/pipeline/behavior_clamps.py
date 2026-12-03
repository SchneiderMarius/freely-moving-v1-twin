"""Stage 00 — build the behavioural clamp states used by every grating replay.

Reconstructs results/general/behavioral_distributions/clamp_values.pkl, the file that
pipeline/grating_replay.py reads to know what behavioural vector to hold the network at.

Provenance. The script that originally wrote that file (2026-04-21) no longer exists in the
repository on either machine; it was a throwaway. The recipe below was recovered by fitting
candidate definitions against the stored `zscore_stats` and `percentiles` fields until every
number reproduced exactly (see the verification block at the bottom, which re-checks this on
every run). The file was subsequently patched in place by _setup_speed_clamps.py, whose
convention is folded in here at step 3.

Recipe
  1. Pool the 10 training segments of all three mice -> 131,890 frames per variable,
     NaN-filled to 0 by np.nan_to_num, exactly as src/dataloader.py does.
  2. zscore_stats: mean/std over ALL frames.
     percentiles : P10/P50/P90 over frames where THAT variable is non-zero.
     The non-zero rule removes eye-tracking failures for phi/th/eyerad (~9-11% of frames, the
     three go to zero together); pitch/roll never hit exactly zero so it is a no-op for them.
     For speed it also removes 15,944 genuinely stationary frames -- see NOTE below.
  3. States. The five non-speed variables get a _P10 / _P90 state each, holding every other
     variable at z = 0 and speed at the stationary baseline. The speed states do NOT come from
     the percentiles: _setup_speed_clamps.py replaced them with round z values, which is what
     every published panel actually used.
         speed_stationary   z = -0.5   ->  0.504 cm/s
         speed_running      z = +1.0   ->  4.412 cm/s
         speed_running_fast z = +1.5   ->  5.715 cm/s

NOTE (flagged, not silently changed). Applying the non-zero rule to speed conditions its
percentiles on "the animal is moving at all", which is a different kind of exclusion from a
tracking failure. It is reproduced here because it is what the published file contains, and it
is inert for the published panels: the speed states are the round z values of step 3, not the
percentiles. The matched-clamp set (_make_matched_clamps.py) deliberately uses all frames for
speed instead, which is why its speed P10 is 0.00 cm/s rather than 0.07.

Writes clamp_values_rebuilt.pkl and verifies it against the live clamp_values.pkl field by
field. It never overwrites the live file; pass --install to replace it, which is refused unless
verification passed.

    python pipeline/behavior_clamps.py              # rebuild + verify against the live file
    python pipeline/behavior_clamps.py --install    # additionally replace the live file
"""
import sys
import pickle
from pathlib import Path

import numpy as np

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_root)); sys.path.insert(0, str(_root / 'src'))
from config import cfg



def main():
    INSTALL = '--install' in sys.argv

    BEHAV_KEYS = ['speed', 'pitch', 'roll', 'phi', 'th', 'eyerad']
    PCTS = (10, 50, 90)
    SWEPT = ['pitch', 'roll', 'phi', 'th', 'eyerad']          # speed is handled separately
    SPEED_STATES = {'speed_stationary': -0.5, 'speed_running': 1.0, 'speed_running_fast': 1.5}
    CONVENTION = ('non-swept vars at z=0; speed baseline z=-0.5 (0.504 cm/s); '
                  'sweep at P10/P90 z-scores; percentiles over that variable\'s non-zero frames')

    out_dir = cfg.behav_dist_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    live_path = out_dir / 'clamp_values.pkl'
    new_path = out_dir / 'clamp_values_rebuilt.pkl'

    # ---- 1. pool the training segments -------------------------------------------------------------
    X = {}
    for k in BEHAV_KEYS:
        parts = []
        for fid in cfg.FILE_IDS:
            p = cfg.segment_dir(fid, 10)
            parts.append(np.concatenate(
                [np.nan_to_num(np.load(f'{p}/train_{k}_seg_{i}.npy')).ravel() for i in range(10)]))
        X[k] = np.concatenate(parts)
    n_frames = len(X[BEHAV_KEYS[0]])
    print(f'pooled training frames: {n_frames}   mice: {list(cfg.FILE_IDS)}')

    # ---- 2. z-score stats (all frames) and percentiles (non-zero frames) ---------------------------
    zscore_stats, percentiles = {}, {}
    print(f"\n{'var':8s} {'mean':>10s} {'std':>10s} {'n_used':>8s} {'n_drop':>7s} "
          f"{'P10':>10s} {'P50':>10s} {'P90':>10s}")
    for k in BEHAV_KEYS:
        arr = X[k]
        mean, std = float(np.mean(arr)), float(np.std(arr))
        zscore_stats[k] = {'mean': mean, 'std': std}
        m = arr != 0
        v = arr[m]
        percentiles[k] = {q: {'raw': float(np.percentile(v, q)),
                              'z': float((np.percentile(v, q) - mean) / (std + 1e-8))}
                          for q in PCTS}
        zscore_stats[k].update({f'p{q}': percentiles[k][q]['raw'] for q in PCTS})
        print(f'{k:8s} {mean:10.4f} {std:10.4f} {int(m.sum()):8d} {int((~m).sum()):7d} '
              + ' '.join(f'{percentiles[k][q]["raw"]:10.4f}' for q in PCTS))

    # ---- 3. build the states -----------------------------------------------------------------------
    def vec(**over):
        v = np.zeros(len(BEHAV_KEYS), float)
        v[BEHAV_KEYS.index('speed')] = SPEED_STATES['speed_stationary']
        for k, z in over.items():
            v[BEHAV_KEYS.index(k)] = z
        return v.tolist()

    states = {'speed_stationary': vec()}
    for k in SWEPT:
        for q in (10, 90):
            states[f'{k}_P{q}'] = vec(**{k: percentiles[k][q]['z']})
    for name, z in SPEED_STATES.items():
        if name != 'speed_stationary':
            v = np.zeros(len(BEHAV_KEYS), float); v[BEHAV_KEYS.index('speed')] = z
            states[name] = v.tolist()

    sm, ss = zscore_stats['speed']['mean'], zscore_stats['speed']['std']
    print(f"\n{len(states)} states  [{', '.join(BEHAV_KEYS)}]")
    for n, v in states.items():
        print(f'  {n:20s} ' + ' '.join(f'{x:+7.3f}' for x in v)
              + f"   speed {v[0] * ss + sm:6.3f} cm/s")

    out = {'states': states, 'zscore_stats': zscore_stats, 'percentiles': percentiles,
           'behav_keys': BEHAV_KEYS, 'n_frames': int(n_frames), 'convention': CONVENTION}

    # ---- 4. verify against the live file ------------------------------------------------------------
    ok = True
    if live_path.exists():
        L = pickle.load(open(live_path, 'rb'))
        print(f'\nVERIFICATION against {live_path.name}')

        def chk(label, a, b, tol=1e-6):
            global ok
            good = abs(a - b) <= tol
            ok &= good
            print(f'  {label:34s} live {a:12.6f}   rebuilt {b:12.6f}   {"ok" if good else "*** DIFF ***"}')

        chk('n_frames', float(L['n_frames']), float(out['n_frames']), 0)
        for k in BEHAV_KEYS:
            chk(f'{k}.mean', L['zscore_stats'][k]['mean'], zscore_stats[k]['mean'])
            chk(f'{k}.std', L['zscore_stats'][k]['std'], zscore_stats[k]['std'])
            for q in PCTS:
                chk(f'{k}.P{q}', L['percentiles'][k][q]['raw'], percentiles[k][q]['raw'])

        only_live = sorted(set(L['states']) - set(states))
        only_new = sorted(set(states) - set(L['states']))
        if only_live or only_new:
            ok = False
            print(f'  *** state sets differ: only live {only_live}  only rebuilt {only_new}')
        for n in sorted(set(L['states']) & set(states)):
            d = float(np.max(np.abs(np.asarray(L['states'][n], float) - np.asarray(states[n], float))))
            ok &= d <= 1e-6
            print(f'  state {n:22s} max|diff| {d:.2e}   {"ok" if d <= 1e-6 else "*** DIFF ***"}')
        print('\n  ALL FIELDS REPRODUCED EXACTLY' if ok else '\n  *** VERIFICATION FAILED ***')
    else:
        ok = False
        print(f'\nno live file at {live_path} — nothing to verify against')

    # ---- 5. write -----------------------------------------------------------------------------------
    pickle.dump(out, open(new_path, 'wb'))
    print(f'\nsaved -> {new_path}')
    if INSTALL:
        if not ok:
            raise SystemExit('refusing to --install: verification did not pass')
        pickle.dump(out, open(live_path, 'wb'))
        print(f'installed -> {live_path}')
    else:
        print(f'live file untouched: {live_path}   (pass --install to replace it)')



if __name__ == "__main__":
    main()
