"""Stage 01b — extract one aligned example window for Figure 1B.

Figure 1B shows "example aligned data streams: world-view frames, behavioral traces, and the
simultaneously recorded V1 population raster". That needs raw segmented data, which lives on the
GPU box, so this script pulls a single short window into a small npz that the figure notebook can
load on any machine.

Window selection is automatic and reported, not hand-picked: it slides over the training frames of
one mouse and scores each candidate on behavioural dynamic range, requiring the window to contain
BOTH stationary and running periods so the panel shows a state transition rather than a flat
stretch. Score = std(speed z) + std(pupil z), subject to >=20% of frames below 0.5 cm/s, >=20%
above 2 cm/s, and >=90% of frames with VALID eye tracking.

The eye-tracking constraint matters twice over. phi/th/eyerad are NaN-filled to exactly 0 on
frames where the pupil was lost (~9% of the session), so (a) plotting those frames draws a pupil
radius of 0 px as if it were a measurement, and (b) an unguarded std(pupil) score is MAXIMISED by
dropouts -- the first version of this script duly picked a window that was 30% dropout. The
validity mask is saved alongside so the figure can draw gaps rather than zeros.

Writes results/<ARCH>/example_window/example_window_<mouse>.npz containing the world-view frames,
all six behavioural traces (raw units), the spike-count matrix, and the provenance of the choice.

    python pipeline/example_window.py                     # default mouse, 15 s
    python pipeline/example_window.py 101521_J559NC 30    # other mouse, 30 s
"""
import os
import sys

import numpy as np

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root); sys.path.insert(0, os.path.join(_root, 'src'))
from config import cfg



def main():
    MOUSE = sys.argv[1] if len(sys.argv) > 1 else '070921_J553RT'
    SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
    BEHAV = ['speed', 'pitch', 'roll', 'phi', 'th', 'eyerad']
    VID_KEY = 'vid_middle'            # raw world-cam frame (uint8), not the shifter-corrected variant
    N_FRAMES_SHOWN = 3                # world-view snapshots saved at full resolution (matches the draft)

    n_bins = int(round(SECS / cfg.DT))
    seg_dir = cfg.segment_dir(MOUSE, 10)
    print(f'mouse {MOUSE} | window {SECS:.0f} s = {n_bins} bins of {cfg.DT*1000:.0f} ms')

    # ---- load the full training series for this mouse ----------------------------------------------
    B = {k: np.concatenate([np.nan_to_num(np.load(f'{seg_dir}/train_{k}_seg_{i}.npy')).ravel()
                            for i in range(10)]) for k in BEHAV}
    NSP = np.concatenate([np.load(f'{seg_dir}/train_nsp_seg_{i}.npy') for i in range(10)], axis=0)
    seg_len = [len(np.load(f'{seg_dir}/train_speed_seg_{i}.npy', mmap_mode='r')) for i in range(10)]
    T, N = NSP.shape
    print(f'  frames {T}  neurons {N}  segments {seg_len}')

    # ---- pick the window ---------------------------------------------------------------------------
    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)

    # Eye tracking fails on phi/th/eyerad simultaneously; those frames are zeros, not measurements.
    valid_eye = ~((B['phi'] == 0) & (B['th'] == 0) & (B['eyerad'] == 0))
    print(f'  eye-valid frames: {valid_eye.sum()}/{len(valid_eye)} ({100*valid_eye.mean():.1f}%)')
    zs, zp = z(B['speed']), z(B['eyerad'])
    best, best_score = None, -np.inf
    # Candidate windows must lie WITHIN one segment: segments are not contiguous in time, so a window
    # straddling a boundary would splice two unrelated moments together.
    off = 0
    for si, L in enumerate(seg_len):
        for s in range(off, off + L - n_bins, 5):
            sl = slice(s, s + n_bins)
            sp = B['speed'][sl]
            frac_stat = float((sp < 0.5).mean())
            frac_run = float((sp > 2.0).mean())
            ve = valid_eye[sl]
            if frac_stat < 0.20 or frac_run < 0.20 or ve.mean() < 0.90:
                continue
            # score on eye-VALID frames only, else dropouts inflate the pupil term
            score = float(zs[sl].std() + zp[sl][ve].std())
            if score > best_score:
                best_score, best = score, (s, si, frac_stat, frac_run)
        off += L
    if best is None:
        raise SystemExit('no window satisfies the stationary/running mix criterion')
    start, seg_i, f_stat, f_run = best
    sl = slice(start, start + n_bins)
    print(f'  chosen: frames {start}-{start+n_bins} (segment {seg_i})  score {best_score:.3f}')
    print(f'          {100*f_stat:.0f}% stationary (<0.5 cm/s), {100*f_run:.0f}% running (>2 cm/s)')
    print(f'          speed {B["speed"][sl].min():.2f}-{B["speed"][sl].max():.2f} cm/s')
    print(f'          eye-valid {100*valid_eye[sl].mean():.1f}% of the window')

    # ---- world-view frames: N_FRAMES_SHOWN evenly spaced snapshots ---------------------------------
    frame_idx_global = np.linspace(start, start + n_bins - 1, N_FRAMES_SHOWN).round().astype(int)
    frames = []
    for g in frame_idx_global:
        c, acc = None, 0
        for i, L in enumerate(seg_len):
            if acc <= g < acc + L:
                c = (i, g - acc); break
            acc += L
        seg_i_f, local = c
        v = np.load(f'{seg_dir}/train_{VID_KEY}_seg_{seg_i_f}.npy', mmap_mode='r')
        frames.append(np.asarray(v[local]))
    frames = np.stack(frames)
    print(f'  frames saved: {frames.shape} {frames.dtype} at t = '
          + ', '.join(f'{(g-start)*cfg.DT:.1f}s' for g in frame_idx_global))

    out_dir = cfg.results_dir / cfg.ARCHITECTURE_NAME / 'example_window'
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f'example_window_{MOUSE}.npz'
    np.savez_compressed(
        dst,
        mouse=MOUSE, dt=cfg.DT, n_bins=n_bins, start_frame=start, segment=seg_i,
        t=np.arange(n_bins) * cfg.DT,
        nsp=NSP[sl].astype(np.int16),                       # [n_bins, N] spike counts
        frames=frames, frame_times=(frame_idx_global - start) * cfg.DT,
        vid_key=VID_KEY, behav_keys=np.array(BEHAV),
        behav=np.stack([B[k][sl] for k in BEHAV]),          # [6, n_bins] raw units
        valid_eye=valid_eye[sl],                            # False where phi/th/eyerad were lost
        frac_stationary=f_stat, frac_running=f_run, score=best_score)
    print(f'\nsaved -> {dst}  ({dst.stat().st_size/1e6:.2f} MB)')



if __name__ == "__main__":
    main()
