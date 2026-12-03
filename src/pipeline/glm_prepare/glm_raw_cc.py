"""Recompute the GLM's UNSMOOTHED (raw) single-neuron correlation, for a like-for-like comparison
with the twin's correlation_raw. The saved h5 only stores cc_test, which is computed on ~2 s
boxcar-smoothed traces (bin_length=40 x 50 ms). Here we reload the exact same test split and
correlate raw predictions against raw test spikes.
Sanity gate: we also recompute the SMOOTHED value the same way the repo does; it must reproduce the
stored cc_test, which proves the test-set alignment is correct."""
import sys, h5py, numpy as np
sys.path.insert(0, ".")
from main.fit_GLM import arg_parser, load_params, load_GLM_data
from Utils.format_data import load_train_test, load_Kfold_data

DATE, ANI = sys.argv[1], sys.argv[2]
H5 = sys.argv[3]
args = arg_parser(jupyter=True)
args.update(dict(date_ani=f"{DATE}/{ANI}", save_dir="~/Research/SensoryMotorPred_Data/data4/",
                 fig_dir="~/Research/SensoryMotorPred_Data/ReviewFigures",
                 data_dir="~/data/Parker2022/", train_shifter=False))
params, file_dict, exp = load_params(1, 0, args, file_dict={})
data, tr_list, te_list = load_train_test(file_dict, **params)
data = load_Kfold_data(data, tr_list[0], te_list[0], params)
out = load_GLM_data(data, params, tr_list[0], te_list[0])
yte = out[6].cpu().numpy()                      # [T, Ncells] raw test spike counts
print("yte:", yte.shape)

with h5py.File(H5, "r") as f:
    pred = np.asarray(f["pred_cv"])             # [nalph, nlam, Ncells, T]
    cc_saved = np.asarray(f["cc_test"])
pred = pred.reshape((-1,) + pred.shape[-2:])
print("pred_cv:", pred.shape, " cc_test saved:", cc_saved.shape)

BL = params["bin_length"]; DT = params["model_dt"]
def smooth(a, axis):
    k = np.ones(BL)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same") / (BL * DT), axis, a)

best = np.zeros(pred.shape[1]); raws = np.zeros(pred.shape[1])
sm_chk = np.zeros(pred.shape[1])
p = pred[0]                                      # single regularisation setting (5-pt sweep -> best kept)
raw = np.array([np.corrcoef(yte[:, c], p[c])[0, 1] for c in range(p.shape[0])])
sp_s = smooth(yte, 0)[BL:-BL]
pr_s = smooth(p, 1)[:, BL:-BL].T
sm = np.array([np.corrcoef(sp_s[:, c], pr_s[:, c])[0, 1] for c in range(p.shape[0])])
print(f"\nSANITY  recomputed smoothed mean={np.nanmean(sm):.4f}  vs stored cc_test mean={np.nanmean(cc_saved):.4f}"
      f"   (match => alignment correct)")
print(f"\nGLM {DATE}_{ANI}  n={raw.size}")
print(f"  RAW (unsmoothed): mean={np.nanmean(raw):.4f}  median={np.nanmedian(raw):.4f}")
print(f"  SMOOTHED (~2 s) : mean={np.nanmean(sm):.4f}  median={np.nanmedian(sm):.4f}")
np.save(f"/tmp/glm_raw_cc_{DATE}.npy", raw)
