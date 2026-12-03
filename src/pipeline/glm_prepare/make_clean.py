"""Copy the distributed 2ds ModelData h5 keeping the native 60x80 video, but dropping the
`top_pts_interp` group (a nested dict that breaks np.isnan in load_train_test) and the unused
8.3 GB `model_eye_vid`. No numeric changes to any retained array."""
import h5py, numpy as np, sys
SRC, DST = sys.argv[1], sys.argv[2]
SKIP = ('model_eye_vid', 'top_pts_interp')
with h5py.File(SRC,'r') as f, h5py.File(DST,'w') as o:
    for k in f.keys():
        if k in SKIP or isinstance(f[k], h5py.Group):
            print('skip', k); continue
        a = f[k]
        if a.ndim >= 3:                      # chunk the big video arrays
            out = o.create_dataset(k, a.shape, dtype='float32')
            for s in range(0, a.shape[0], 4000):
                e = min(s+4000, a.shape[0]); out[s:e] = np.asarray(a[s:e], dtype=np.float32)
            print('copy', k, a.shape)
        else:
            o.create_dataset(k, data=a[()]); print('copy', k, a.shape)
print('WROTE', DST)
