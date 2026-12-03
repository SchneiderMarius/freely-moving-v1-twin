"""
pipeline/cross_mouse.py — cross-mouse generalization at the CANONICAL config.

Supersedes 07_cross_mouse.py for Figure 1 panel E. The original is kept unmodified as the
record of what produced the legacy panel; it is NOT runnable as written (args.shifter is
never set, models_dir points at a directory that does not exist, and lam_l1 silently
defaults to 0). It was also configured for a different model than the canonical twin
(hidden 128, behav_dim 11 + velocities, minmax, vid_shift_mean, batch 32, lr 3e-4).

This version trains the SAME model the rest of the paper characterises, so panel E is a
statement about the canonical twin. Every hyperparameter below is taken from
pipeline/train.py's Args. Deltas vs 07_cross_mouse.py are marked [CANON].

Leave-one-mouse-out cross-mouse generalization + sample-efficiency experiment.

Design (following Wang 2025 / Lurz 2021):
  - For each held-out mouse:
      1. Pretrain shared core on the other 2 mice (full data)
      2. Sample-efficiency sweep on held-out mouse:
          A. Frozen core (readout only trained) — tests representational generalization
          B. Fine-tuned core (low-LR core + readout) — tests adaptability
          C. No pretrain / individualized baseline — direct from scratch

Key principle:
  - args.file_ids   = ARCHITECTURAL scope (all mice always, for readout dict shape)
  - args.file_ids set to training mice ONLY for dataloaders (inside train_model_amp)
  - Pretraining always uses full segments (10); only readout-training fraction is swept
"""

import sys, os
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))

import os
import copy
import torch
import numpy as np

from config import cfg
from training import train_model_amp, freeze_for_transfer, get_num_neurons

# ============================================================
# Configuration — paths via config.py
# ============================================================

FILE_IDS = cfg.FILE_IDS
SEGMENT_SWEEP = [1, 2, 3, 5, 8, 10]
WEIGHT_DIR = str(cfg.results_dir / "weights_generalize")
MODEL_NAME = "FoundationFiLMLSTMCombiner_v5"
LAM_L1 = 1        # [CANON] canonical readout L1; train_model_amp defaults to 0.0


# get_num_neurons imported from training.py


def load_model_class(model_name, models_dir=None):
    """
    Dynamically import and return a model class.

    ``models_dir`` defaults to this repo's ``src/models``, resolved from ``__file__`` rather
    than the working directory: the old default was the cwd-relative string "models", which
    only resolved when the process happened to be started inside ``src/``.
    """
    import importlib.util, sys
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models")
    spec = importlib.util.spec_from_file_location(
        model_name, os.path.join(models_dir, f"{model_name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[model_name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, model_name)


def make_args(**overrides):
    """Create a simple args namespace."""
    from types import SimpleNamespace
    defaults = dict(
        file_ids=FILE_IDS,
        num_neurons=None,
        segment_num=10,
        segment_num_use=10,
        freeze_core=False,
        behav_mode="orig_all_behave",      # [CANON] was orig_all_behave_velo
        behav_dim=cfg.BEHAV_DIM,           # [CANON] was 11 (velocity-augmented)
        seq_len=5,
        vid_type="vid_mean",               # [CANON] was vid_shift_mean
        normalize_behavior="zscore",       # [CANON] was minmax
        batch_size=256,                    # [CANON] was 32
        learning_rate=4e-4,                # [CANON] was 3e-4
        epochs=100,
        seed=0,                            # [CANON] was 42
        hidden_size=512,                   # [CANON] was 128
        lstm_hidden=512,                   # [CANON] explicit (model getattr default)
        shifter=True,                      # [CANON] REQUIRED by the model; absent before
        best_train_path=None,
        best_val_path=None,
        summary_path=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


# ============================================================
# Validation guard
# ============================================================

def validate_args_before_model_init(args):
    """Assert args are consistent before ModelClass(args) is called."""
    assert isinstance(args.behav_dim, int) and args.behav_dim > 0, \
        f"args.behav_dim must be a positive int, got {args.behav_dim}"
    assert args.num_neurons is not None, "args.num_neurons must be set"
    missing = [fid for fid in args.file_ids if fid not in args.num_neurons]
    assert not missing, f"args.num_neurons missing keys: {missing}"
    print(f"[Validate] file_ids={args.file_ids}, behav_dim={args.behav_dim}, "
          f"num_neurons={args.num_neurons}")


# ============================================================
# Main experiment loop
# ============================================================

def run_cross_mouse_generalization(args_base, device, ModelClass):
    """
    Leave-one-mouse-out cross-mouse generalization with sample-efficiency sweep.

    For each held-out mouse:
      1. Pretrain core on other mice (full data)
      2. For each segment_num in SEGMENT_SWEEP:
         A. Frozen core transfer
         B. Fine-tuned core transfer
         C. Individualized baseline (no pretrain)
    """
    # Created here rather than at module level: importing this module must have no side
    # effects, so a notebook can call these functions without touching the filesystem.
    os.makedirs(WEIGHT_DIR, exist_ok=True)

    for heldout_mouse in FILE_IDS:
        print(f"\n{'='*60}")
        print(f"HELD-OUT MOUSE: {heldout_mouse}")
        print(f"{'='*60}")

        # --------------------------------------------------------
        # STEP 1: PRETRAIN CORE ON OTHER MICE (full data)
        # --------------------------------------------------------
        print("\n--- PRETRAINING ---")

        args = copy.copy(args_base)

        # ARCHITECTURE: all mice (readout dict must contain every mouse)
        args.file_ids = list(FILE_IDS)
        args.num_neurons = {fid: get_num_neurons(fid, segment_num=10) for fid in args.file_ids}
        validate_args_before_model_init(args)
        core_model = ModelClass(args).to(device)

        # DATA: only non-held-out mice
        args.file_ids = [m for m in FILE_IDS if m != heldout_mouse]
        args.freeze_core = False
        args.segment_num_use = 10  # pretrain always on full data

        pretrain_stem = f"{WEIGHT_DIR}/{MODEL_NAME}_heldout_{heldout_mouse}_pretrain"
        args.best_train_path = f"{pretrain_stem}_train.pth"
        args.best_val_path   = f"{pretrain_stem}_val.pth"
        args.summary_path    = f"{pretrain_stem}_summary.pkl"

        pretrained_core, _, _ = train_model_amp(core_model, args, device, MODEL_NAME, lam_l1=LAM_L1)
        core_path = f"{WEIGHT_DIR}/{MODEL_NAME}_heldout_{heldout_mouse}_core.pth"
        torch.save(pretrained_core.state_dict(), core_path)
        print(f"Pretrained core saved to {core_path}")

        # --------------------------------------------------------
        # STEP 2: SAMPLE-EFFICIENCY SWEEP ON HELD-OUT MOUSE
        # --------------------------------------------------------
        for segment_num in SEGMENT_SWEEP:
            print(f"\n  --- segment_num={segment_num} ---")

            # ---- (A) FROZEN CORE TRANSFER ----
            print(f"  (A) Frozen core transfer [seg={segment_num}]")
            args_a = copy.copy(args_base)

            # Architecture: all mice
            args_a.file_ids = list(FILE_IDS)
            args_a.num_neurons = {fid: get_num_neurons(fid, segment_num=10) for fid in args_a.file_ids}
            validate_args_before_model_init(args_a)
            frozen_model = ModelClass(args_a).to(device)
            frozen_model.load_state_dict(torch.load(core_path, map_location=device), strict=True)

            # Freeze everything except readouts
            for n, p in frozen_model.named_parameters():
                p.requires_grad = "readouts" in n

            # Data: held-out mouse only, reduced segments
            args_a.file_ids = [heldout_mouse]
            args_a.num_neurons = {heldout_mouse: get_num_neurons(heldout_mouse, segment_num=10)}
            args_a.segment_num_use = segment_num
            args_a.freeze_core = True

            stem_a = f"{WEIGHT_DIR}/{MODEL_NAME}_heldout_{heldout_mouse}_transfer_frozen_seg{segment_num}"
            args_a.best_train_path = f"{stem_a}_train.pth"
            args_a.best_val_path   = f"{stem_a}_val.pth"
            args_a.summary_path    = f"{stem_a}_summary.pkl"

            train_model_amp(frozen_model, args_a, device, MODEL_NAME, lam_l1=LAM_L1)

            # ---- (B) FINE-TUNED CORE TRANSFER ----
            print(f"  (B) Fine-tuned core transfer [seg={segment_num}]")
            args_b = copy.copy(args_base)

            # Architecture: all mice
            args_b.file_ids = list(FILE_IDS)
            args_b.num_neurons = {fid: get_num_neurons(fid, segment_num=10) for fid in args_b.file_ids}
            validate_args_before_model_init(args_b)
            finetune_model = ModelClass(args_b).to(device)
            finetune_model.load_state_dict(torch.load(core_path, map_location=device), strict=True)

            # All parameters trainable (fine-tune with two-tier LR handled below)
            for n, p in finetune_model.named_parameters():
                p.requires_grad = True

            # Data: held-out mouse only, reduced segments
            args_b.file_ids = [heldout_mouse]
            args_b.num_neurons = {heldout_mouse: get_num_neurons(heldout_mouse, segment_num=10)}
            args_b.segment_num_use = segment_num
            args_b.freeze_core = False

            stem_b = f"{WEIGHT_DIR}/{MODEL_NAME}_heldout_{heldout_mouse}_transfer_finetune_seg{segment_num}"
            args_b.best_train_path = f"{stem_b}_train.pth"
            args_b.best_val_path   = f"{stem_b}_val.pth"
            args_b.summary_path    = f"{stem_b}_summary.pkl"

            # NOTE: for fine-tune, use two parameter groups with lower LR on core
            # This is handled separately if you want two-tier LR; here we use full LR for simplicity
            # For two-tier: core_params LR = 0.1 * readout LR
            train_model_amp(finetune_model, args_b, device, MODEL_NAME, lam_l1=LAM_L1)

            # ---- (C) NO PRETRAIN / INDIVIDUALIZED BASELINE ----
            print(f"  (C) Individualized baseline [seg={segment_num}]")
            args_c = copy.copy(args_base)

            # Architecture: single held-out mouse only
            args_c.file_ids = [heldout_mouse]
            args_c.num_neurons = {heldout_mouse: get_num_neurons(heldout_mouse, segment_num=10)}
            validate_args_before_model_init(args_c)
            fresh_model = ModelClass(args_c).to(device)

            args_c.segment_num_use = segment_num
            args_c.freeze_core = False

            stem_c = f"{WEIGHT_DIR}/{MODEL_NAME}_heldout_{heldout_mouse}_direct_seg{segment_num}"
            args_c.best_train_path = f"{stem_c}_train.pth"
            args_c.best_val_path   = f"{stem_c}_val.pth"
            args_c.summary_path    = f"{stem_c}_summary.pkl"

            train_model_amp(fresh_model, args_c, device, MODEL_NAME, lam_l1=LAM_L1)

    print("\nAll experiments complete.")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # [CANON] models_dir was "models", which does not exist (the package is src/models)
    ModelClass = load_model_class(MODEL_NAME, models_dir=os.path.join(_root, "src", "models"))

    # [CANON] no overrides — make_args now holds the canonical config verbatim
    args_base = make_args()

    run_cross_mouse_generalization(args_base, device, ModelClass)
