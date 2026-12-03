"""One-step conditioning: distributed dt025/60x80 h5 -> canonical dt050/30x40 GLM input.
Combines the four steps validated on mouse 070921:
  (1) keep only the keys load_train_test tolerates, (2) squeeze (T,1)->(T,) movement arrays,
  (3) rebin 25->50 ms (spikes SUM, everything else MEAN = interpolation-at-bin-centre),
  (4) 2x INTER_AREA spatial downsample 60x80 -> 30x40.
"""
import h5py, numpy as np, cv2, sys
SRC, DST = sys.argv[1], sys.argv[2]
KEEP = ['model_active','model_gz','model_nsp','model_phi','model_pitch','model_roll',
        'model_t','model_th','model_vid_sm','model_vid_sm_shift','unit_nums']
SUM = {'model_nsp'}
with h5py.File(SRC,'r') as f, h5py.File(DST,'w') as o:
    T = f['model_nsp'].shape[0]; T2 = (T//2)*2; n = T2//2
    print(f'{T} dt025 -> {n} dt050 samples')
    for k in KEEP:
        if k not in f: print('MISSING', k); continue
        a = f[k]
        if k == 'unit_nums':
            o.create_dataset(k, data=a[()]); print('copy', k, a.shape); continue
        if a.ndim >= 3:
            H, W = a.shape[1], a.shape[2]; h, w = H//2, W//2
            out = o.create_dataset(k, (n,h,w), dtype='float32')
            for s in range(0, n, 4000):
                e = min(s+4000, n)
                blk = np.asarray(a[2*s:2*e], dtype=np.float32).reshape(e-s,2,H,W).mean(axis=1)
                out[s:e] = np.stack([cv2.resize(fr,(w,h),interpolation=cv2.INTER_AREA) for fr in blk])
            print(f'{k}: {a.shape} -> {out.shape}')
        else:
            v = np.asarray(a[()], dtype=np.float64)
            if v.ndim == 2 and v.shape[1] == 1: v = v.ravel()      # squeeze (T,1)->(T,)
            v = v[:T2]
            r = (v.reshape(n,2,*v.shape[1:]).sum(1) if k in SUM
                 else v.reshape(n,2)[:,0] if k == 'model_t'
                 else v.reshape(n,2,*v.shape[1:]).mean(1))
            o.create_dataset(k, data=r); print(f'{k}: {v.shape} -> {r.shape}')
print('WROTE', DST)
