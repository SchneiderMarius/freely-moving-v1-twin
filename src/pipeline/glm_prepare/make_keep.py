"""Retain exactly the time-series keys + unit_nums that Utils/format_data.load_train_test expects
(it time-masks every other key). Drops per-neuron metadata (exh_inh, Wn_depth_from_layer5,
bad_units) — preserved in the original file and read separately when needed."""
import h5py, numpy as np, sys
SRC, DST = sys.argv[1], sys.argv[2]
KEEP = ['model_active','model_gz','model_nsp','model_phi','model_pitch','model_roll',
        'model_t','model_th','model_vid_sm','model_vid_sm_shift','unit_nums']
with h5py.File(SRC,'r') as f, h5py.File(DST,'w') as o:
    for k in KEEP:
        if k not in f: print('MISSING', k); continue
        a = f[k]
        if a.ndim >= 3:
            out = o.create_dataset(k, a.shape, dtype='float32')
            for s in range(0, a.shape[0], 8000):
                e = min(s+8000, a.shape[0]); out[s:e] = np.asarray(a[s:e], dtype=np.float32)
        else:
            o.create_dataset(k, data=a[()])
        print('keep', k, a.shape)
    print('dropped:', [k for k in f.keys() if k not in KEEP])
print('WROTE', DST)
