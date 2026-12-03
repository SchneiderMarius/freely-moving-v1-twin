"""Reconstruct FM_MovAvg_dt025.npy — the freely-moving movement normalisation constants that
format_data.load_train_test loads but that were not shipped with the dataset.
Layout (from Utils/format_data.py:649-663): row0 = mean, row1 = std, columns = [th, phi, roll,
pitch, speed, eyerad]. Computed on the SAME active-timepoint subset the loader uses
(model_active >= 0.5, NaNs dropped), so the z-scoring is self-consistent."""
import h5py, numpy as np, sys
SRC, DST = sys.argv[1], sys.argv[2]
with h5py.File(SRC,'r') as f:
    act = np.asarray(f['model_active']).ravel()
    cols = {}
    for k in ['model_th','model_phi','model_roll','model_pitch']:
        cols[k] = np.asarray(f[k]).ravel()
good = act >= 0.5
for v in cols.values(): good &= np.isfinite(v)
print('active+finite timepoints:', int(good.sum()), '/', good.size)
out = np.zeros((2,6))
for i,k in enumerate(['model_th','model_phi','model_roll','model_pitch']):
    v = cols[k][good]; out[0,i] = np.nanmean(v); out[1,i] = np.nanstd(v)
    print(f'  {k:12s} mean={out[0,i]:+9.4f} std={out[1,i]:8.4f}')
out[1,4:] = 1.0    # speed/eyerad not in this file; only used when --use_spdpup
np.save(DST, out); print('WROTE', DST, out.shape)
