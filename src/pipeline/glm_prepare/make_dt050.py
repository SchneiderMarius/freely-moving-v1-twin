"""Rebin the distributed dt025 ModelData to dt050 — the repo's DEFAULT model_dt (fit_GLM.py:492)
and a match to the twin (48 ms) / Allen (49 ms).

Exactness: a 50 ms bin spans exactly two 25 ms bins.
  spikes (model_nsp)  -> SUM of the two sub-bins            (exact: counts are additive)
  video / behaviour   -> MEAN of the two sub-bins           (the 50 ms bin centre lies exactly
                         midway between the two 25 ms bin centres, so the mean IS the
                         interpolation-at-centre that grab_aligned_data performs)
  model_t             -> first sub-bin timestamp
Odd trailing sample dropped. Also downsamples video 2x (INTER_AREA) to the canonical 30x40.
"""
import h5py, numpy as np, cv2, sys
SRC, DST = sys.argv[1], sys.argv[2]
SUM_KEYS = {'model_nsp'}
KEEP = ['model_active','model_gz','model_nsp','model_phi','model_pitch','model_roll',
        'model_t','model_th','model_vid_sm','model_vid_sm_shift','unit_nums']
with h5py.File(SRC,'r') as f, h5py.File(DST,'w') as o:
    T = f['model_nsp'].shape[0]; T2 = (T//2)*2; n = T2//2
    print(f'{T} dt025 samples -> {n} dt050 samples')
    for k in KEEP:
        if k not in f: print('MISSING', k); continue
        a = f[k]
        if k == 'unit_nums':
            o.create_dataset(k, data=a[()]); print('copy', k); continue
        if a.ndim >= 3:                                   # video: rebin in time, then 2x downsample
            H, W = a.shape[1], a.shape[2]; h, w = H//2, W//2
            out = o.create_dataset(k, (n, h, w), dtype='float32')
            CH = 4000
            for s in range(0, n, CH):
                e = min(s+CH, n)
                blk = np.asarray(a[2*s:2*e], dtype=np.float32)
                blk = blk.reshape(e-s, 2, H, W).mean(axis=1)          # 25->50 ms
                out[s:e] = np.stack([cv2.resize(fr, (w,h), interpolation=cv2.INTER_AREA) for fr in blk])
            print(f'{k}: {a.shape} -> {out.shape}')
        else:
            v = np.asarray(a[()]).astype(np.float64)
            v = v[:T2] if v.ndim == 1 else v[:T2]
            if k in SUM_KEYS:   r = v.reshape(n, 2, *v.shape[1:]).sum(axis=1)
            elif k == 'model_t': r = v.reshape(n, 2)[:, 0]
            else:               r = v.reshape(n, 2, *v.shape[1:]).mean(axis=1)
            o.create_dataset(k, data=r); print(f'{k}: {v.shape} -> {r.shape}')
print('WROTE', DST)
