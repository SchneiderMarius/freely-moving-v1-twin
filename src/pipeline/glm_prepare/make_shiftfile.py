"""Create ModelWC_shifted_dt025_MovModel1.h5 — the shifter-corrected worldcam that fit_GLM expects
as an external file (normally produced by their shifter stage, ModRun=-1). The distributed dataset
already ships the shifter-corrected video as `model_vid_sm_shift`; we simply re-export it through
their OWN loader so the active-timepoint masking/indexing matches exactly what train_idx/test_idx
address. No numeric modification of the video."""
import sys; sys.path.insert(0,".")
import numpy as np
from main.fit_GLM import arg_parser, load_params
from Utils.format_data import load_train_test
import Utils.io_dict_to_hdf5 as ioh5

args = arg_parser(jupyter=True)
args["date_ani"]="070921/J553RT"
args["save_dir"]="~/Research/SensoryMotorPred_Data/data4/"
args["fig_dir"]="~/Research/SensoryMotorPred_Data/ReviewFigures"
args["data_dir"]="~/data/Parker2022/"
args["train_shifter"]=False
params, file_dict, exp = load_params(1,0,args,file_dict={})
data, tr, te = load_train_test(file_dict, **params)
v = data["model_vid_sm_shift"]
print("masked model_vid_sm_shift:", v.shape, v.dtype)
print("model_nsp:", data["model_nsp"].shape)
assert v.shape[0] == data["model_nsp"].shape[0], "T mismatch vs nsp"
out = params["save_dir"]/params["exp_name"]/"ModelWC_shifted_dt{:03d}_MovModel{:d}.h5".format(int(params["model_dt"]*1000),1)
out.parent.mkdir(parents=True, exist_ok=True)
ioh5.save(out, {"model_vid_sm_shift": np.asarray(v, dtype=np.float32)})
print("WROTE", out)
