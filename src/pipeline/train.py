"""
pipeline/train.py  —  Pipeline 3: Train FoundationFiLMLSTMCombiner_v5
====================================================================
Exact reproduction of the training configuration from benchmark notebook
and training function (train_model_amp).

Confirmed parameters (from benchmark notebook + recovered weights filenames)
-----------------------------------------------------------------------------
  Model:       FoundationFiLMLSTMCombiner_v5
  seq_len:     5
  hidden_size: 512
  lstm_hidden: 512
  behav_mode:  "orig_all_behave_velo"   (11-dim behavioral state)
  behav_dim:   11
  vid_type:    "vid_mean"               (NOT vid_shift_mean — confirmed from notebook)
  normalize_behavior: "zscore"          (confirmed from benchmark notebook)
  shifter:     True                     (confirmed, annotated as IMPORTANT in notebook)
  batch_size:  256
  learning_rate: 0.0004
  epochs:      100
  l1_lambda:   1                        (lam_l1=1, confirmed from weights filenames)
  lam_l1_attention: 0 (FiLM L1 only via compute_l1_film inside train_model_amp)
  weight_decay: 0.0
  seed:        0

Weight file naming convention (from benchmark notebook)
---------------------------------------------------------
  {weight_dir}/{model_name}_l1_{lam}_behave_dim_{dim}_norm_{norm}_train.pth
  {weight_dir}/{model_name}_l1_{lam}_behave_dim_{dim}_norm_{norm}_val.pth
  {weight_dir}/{model_name}_l1_{lam}_behave_dim_{dim}_norm_{norm}_summary.pkl
"""

import os
import sys
import torch
import numpy as np

# Add project root to path
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))

from config import cfg
from training import train_model_amp, get_num_neurons, set_random_seed

MODEL_DIR  = "./models"
FILE_IDS   = cfg.FILE_IDS


class Args:
    """Exact training configuration — do not modify without justification."""
    # Data
    file_ids           = None          # set at runtime
    num_neurons        = None          # set at runtime
    vid_type           = cfg.VID_TYPE
    segment_num        = 10
    segment_num_use    = 10
    normalize_behavior = cfg.NORMALIZE
    behav_mode         = cfg.BEHAV_MODE
    behav_dim          = cfg.BEHAV_DIM

    # Model
    hidden_size        = 512
    lstm_hidden        = 512
    shifter            = True          # IMPORTANT: always True (noted in notebook)
    seq_len            = 5

    # Training
    # seed: overridable for multi-seed robustness runs (default 0 = canonical model)
    seed               = int(os.environ.get("V1TWIN_SEED", "0"))
    epochs             = 100
    batch_size         = 256
    learning_rate      = 0.0004

    # Paths (set at runtime)
    best_val_path      = None
    best_train_path    = None
    summary_path       = None
    weight_dir         = str(cfg.weights_dir)


def load_model_class(model_name, models_dir="models"):
    """Load model class by name. Handles classes in shared module files."""
    import importlib
    # First try direct module import
    module_path = f"{models_dir}.{model_name}"
    try:
        module = importlib.import_module(module_path)
        return getattr(module, model_name)
    except (ImportError, ModuleNotFoundError):
        pass
    # For classes sharing a module file (e.g., _no_behave variant in same .py)
    # Try the base model name as module
    base_name = model_name.rsplit("_no_behave", 1)[0]
    if base_name != model_name:
        module_path = f"{models_dir}.{base_name}"
        try:
            module = importlib.import_module(module_path)
            return getattr(module, model_name)
        except (ImportError, AttributeError) as e:
            raise ImportError(f"Could not load '{model_name}' from {module_path}: {e}")
    raise ImportError(f"Could not load '{model_name}'")


def run_main_training(
    # V1TWIN_MODEL overrides the architecture (must be src/models/<name>.py defining class <name>).
    # Default is the canonical model; the alternatives in src/models/ are exploratory only.
    model_name  = os.environ.get("V1TWIN_MODEL", "FoundationFiLMLSTMCombiner_v5"),
    file_ids    = FILE_IDS,
    lam_l1      = 1,
    weight_dir  = str(cfg.weights_dir),
    data_root   = str(cfg.data_root),
):
    """
    Train the main model with the confirmed hyperparameters.
    Reproduces the run that produced the best published results
    (behav_dim=11, zscore, lam_l1=1).
    """
    os.makedirs(weight_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if not torch.cuda.is_available():
        print("WARNING: No CUDA detected. Training will be extremely slow.")

    args = Args()
    set_random_seed(args.seed)
    torch.cuda.empty_cache()

    # Set data paths
    # The dataloader uses:
    #   {str(cfg.data_root)}/mouse-data-{segment_num}-segment-split-70-30-48ms/{file_id}/
    # We patch the dataloader's ROOT_DIR via args implicitly — but since the
    # dataloader hardcodes the path, update it here if your path differs.
    # If needed, edit MouseDatasetSegNewBehav.ROOT_DIR_SEG in dataloader.py.

    args.file_ids    = file_ids
    args.num_neurons = {fid: get_num_neurons(fid, segment_num=args.segment_num)
                        for fid in file_ids}
    args.segment_num_use = args.segment_num  # use full data

    # Weight paths following exact naming convention from benchmark notebook
    stem = (f"{weight_dir}/"
            + cfg.weight_basename(model_name, lam_l1, args.behav_dim,
                                  args.normalize_behavior, seed=args.seed))
    args.best_train_path = f"{stem}_train.pth"
    args.best_val_path   = f"{stem}_val.pth"
    args.summary_path    = f"{stem}_summary.pkl"

    print(f"\nTraining: {model_name}")
    print(f"  behav_mode:  {args.behav_mode} (dim={args.behav_dim})")
    print(f"  normalize:   {args.normalize_behavior}")
    print(f"  l1_lambda:   {lam_l1}")
    print(f"  vid_type:    {args.vid_type}")
    print(f"  shifter:     {args.shifter}")
    print(f"  seq_len:     {args.seq_len}")
    print(f"  neurons:     {args.num_neurons}")
    print(f"  weights →    {args.best_val_path}")

    ModelClass = load_model_class(model_name)
    model = ModelClass(args).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters:  {n_params/1e6:.2f}M")

    train_model_amp(
        model, args, device, model_name,
        lam_l1=lam_l1,
        # FiLM/attention L1. The old benchmark notebook's 6-dim cell set l1_attention_values=[1];
        # the reconstruction has always passed 0. Overridable to test that difference.
        lam_l1_attention=float(os.environ.get("V1TWIN_L1_ATTN", "0.0")),
        weight_decay=0.0,
    )

    print(f"\nTraining complete. Best val weights: {args.best_val_path}")
    return args.best_val_path


def run_no_shifter_training(
    file_ids    = FILE_IDS,
    lam_l1      = 1,
):
    """
    Train BehavioralTwinV1NoShifter:
      - No shifter module
      - Input images: vid_mean_shifted (VAE-inpainted, gaze-corrected)
      - Weights written to cfg.weights_dir/no_shifter/ — existing weights untouched

    Pre-requisite: shift-corrected images must already exist (produced in the working repo by
_generate_shift_corrected_images.py, which is not distributed here — see README, Data).
    """
    from src.config_no_shifter import cfg_ns

    model_name = "FoundationFiLMLSTMCombiner_v5"
    weight_dir = str(cfg_ns.weights_dir)
    os.makedirs(weight_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    args = Args()
    # Override with no-shifter config values
    args.shifter  = False
    args.vid_type = cfg_ns.VID_TYPE   # "vid_mean_shifted_ae"

    args.file_ids        = file_ids
    args.num_neurons     = {fid: get_num_neurons(fid, segment_num=args.segment_num)
                            for fid in file_ids}
    args.segment_num_use = args.segment_num

    stem = (f"{weight_dir}/"
            + cfg.weight_basename(model_name, lam_l1, args.behav_dim,
                                  args.normalize_behavior, seed=args.seed))
    args.best_train_path = f"{stem}_train.pth"
    args.best_val_path   = f"{stem}_val.pth"
    args.summary_path    = f"{stem}_summary.pkl"

    print(f"\nTraining: {model_name}  [NO SHIFTER VARIANT]")
    print(f"  vid_type:    {args.vid_type}")
    print(f"  shifter:     {args.shifter}")
    print(f"  behav_mode:  {args.behav_mode} (dim={args.behav_dim})")
    print(f"  weights →    {args.best_val_path}")

    ModelClass = load_model_class(model_name)
    set_random_seed(args.seed)
    torch.cuda.empty_cache()
    model = ModelClass(args).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters:  {n_params/1e6:.2f}M")

    train_model_amp(
        model, args, device, model_name,
        lam_l1=lam_l1,
        # FiLM/attention L1. The old benchmark notebook's 6-dim cell set l1_attention_values=[1];
        # the reconstruction has always passed 0. Overridable to test that difference.
        lam_l1_attention=float(os.environ.get("V1TWIN_L1_ATTN", "0.0")),
        weight_decay=0.0,
    )

    print(f"\nTraining complete. Best val weights: {args.best_val_path}")
    return args.best_val_path


def run_ablation_no_behave(
    file_ids   = FILE_IDS,
    lam_l1     = 1,
    weight_dir = str(cfg.weights_dir),
):
    """
    Train the ablated (no behavioral modulation) model for comparison.
    Uses FoundationFiLMLSTMCombiner_v5_no_behave.
    """
    model_name = "FoundationFiLMLSTMCombiner_v5_no_behave"
    return run_main_training(
        model_name=model_name,
        file_ids=file_ids,
        lam_l1=lam_l1,
        weight_dir=weight_dir,
    )


def run_behavioral_sweep(
    model_name = "FoundationFiLMLSTMCombiner_v5",
    file_ids   = FILE_IDS,
    weight_dir = str(cfg.weights_dir),
):
    """
    Sweep over behavioral modes and L1 values — reproduces the full
    benchmark from the notebook (used to select the best configuration).
    """
    behavior_configs = [
        ("orig",                2),
        ("orig_all_behave",     6),
        ("orig_all_behave_velo",11),
    ]
    l1_values = [0.0, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 1e-2, 1]
    norm_modes = ["zscore"]  # "minmax" if you want to test both

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ModelClass = load_model_class(model_name)
    os.makedirs(weight_dir, exist_ok=True)

    for norm in norm_modes:
        for behav_mode, behav_dim in behavior_configs:
            for lam_l1 in l1_values:
                args = Args()
                args.file_ids    = file_ids
                args.num_neurons = {fid: get_num_neurons(fid, segment_num=args.segment_num)
                                    for fid in file_ids}
                args.segment_num_use = args.segment_num
                args.behav_mode  = behav_mode
                args.behav_dim   = behav_dim
                args.normalize_behavior = norm

                stem = (f"{weight_dir}/"
                        + cfg.weight_basename(model_name, lam_l1, behav_dim, norm,
                                              seed=args.seed))
                args.best_train_path = f"{stem}_train.pth"
                args.best_val_path   = f"{stem}_val.pth"
                args.summary_path    = f"{stem}_summary.pkl"

                print(f"\n--- {model_name} | {behav_mode} | norm={norm} | l1={lam_l1} ---")
                model = ModelClass(args).to(device)
                set_random_seed(args.seed)
                train_model_amp(model, args, device, model_name, lam_l1=lam_l1)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["main", "ablation", "sweep", "no_shifter"],
                   default="main",
                   help="main: train best config; "
                        "ablation: train no-behave variant; "
                        "sweep: full benchmark sweep; "
                        "no_shifter: train without shifter on inpainted images")
    p.add_argument("--weight_dir", default=str(cfg.weights_dir))
    p.add_argument("--data_root",  default=str(cfg.data_root))
    p.add_argument("--lam_l1",    type=float, default=1)
    args = p.parse_args()

    if args.mode == "main":
        run_main_training(
            weight_dir=args.weight_dir,
            data_root=args.data_root,
            lam_l1=args.lam_l1,
        )
    elif args.mode == "ablation":
        run_ablation_no_behave(weight_dir=args.weight_dir)
    elif args.mode == "sweep":
        run_behavioral_sweep(weight_dir=args.weight_dir)
    elif args.mode == "no_shifter":
        run_no_shifter_training(lam_l1=args.lam_l1)
