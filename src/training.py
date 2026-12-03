"""
train_model_amp - Recovered from chat history
Main training function for FoundationFiLMLSTMCombiner_v5 and related models.

Key conventions:
  - args.file_ids          : list of mouse IDs used for DATA (dataloaders)
  - args.num_neurons       : dict {file_id: int} — must match args.file_ids before ModelClass(args)
  - args.segment_num_use   : int, controls TRAINING data fraction (test always uses 10)
  - args.freeze_core       : bool, if True freeze all params except readouts
  - args.behav_dim         : int, must be set before model init (2/3/6/11 depending on behav_mode)
  - args.behav_mode        : str, e.g. "orig_all_behave_velo"
"""

import os
import pickle
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import ConcatDataset

from config import cfg
from dataloader import MouseDatasetSegNewBehav


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def set_random_seed(seed=0, deterministic=None):
    """Set random seed for reproducibility across all backends.

    `deterministic` (default: V1TWIN_DETERMINISTIC, off) additionally pins cuDNN to deterministic
    kernels and sets PYTHONHASHSEED, as the original training code did
    (`archive/benchmark.py:set_random_seed(seed, deterministic=True)`, which produced the canonical
    checkpoint). Without it, two runs with the same seed diverge — the reason the seed-0 rerun did
    not reproduce the canonical model. Off by default so existing runs are unchanged.
    """
    if deterministic is None:
        deterministic = os.environ.get("V1TWIN_DETERMINISTIC", "0") == "1"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        print(f"[seed] deterministic mode ON (cudnn.deterministic=True, benchmark=False), seed={seed}")


# Neuron count per session. Read from the preprocessed spike data when it is available; the
# recordings are not redistributed with this repository, so the counts are also shipped in
# data/neuron_counts.json. Only the COUNT is needed to construct the model, which is what makes
# the grating replay and the figures reproducible from the released checkpoint alone.
_NEURON_COUNTS_JSON = Path(__file__).resolve().parents[1] / "data" / "neuron_counts.json"


def get_num_neurons(file_id, segment_num=10):
    """Neuron count for a session, from the preprocessed spike data or the shipped metadata."""
    seg_dir = cfg.segment_dir(file_id, segment_num)
    nsp_path = seg_dir / "train_nsp_seg_0.npy"
    if nsp_path.exists():
        arr = np.load(str(nsp_path), mmap_mode="r")
        return arr.shape[1]
    if _NEURON_COUNTS_JSON.exists():
        import json
        counts = json.load(open(_NEURON_COUNTS_JSON))
        if file_id in counts:
            return int(counts[file_id])
    raise FileNotFoundError(
        f"No spike data at {nsp_path} and no entry for {file_id} in {_NEURON_COUNTS_JSON}. "
        "See the README for how to obtain the recordings, or add the neuron count to that file.")

def smoothing_with_np_conv(arr, kernel_size=41):
    """Smooth a 2D array [T, N] along time axis with uniform kernel.
    Default 41 frames = 2 seconds at 48ms bins, matching Xu2023."""
    kernel = np.ones(kernel_size) / kernel_size
    return np.stack([np.convolve(arr[:, i], kernel, mode="same") for i in range(arr.shape[1])], axis=1)


def cor_in_time(pred, label):
    """Pearson correlation per neuron across time. Returns array [N_neurons]."""
    pred = pred - pred.mean(0, keepdims=True)
    label = label - label.mean(0, keepdims=True)
    num = (pred * label).sum(0)
    denom = np.sqrt((pred ** 2).sum(0) * (label ** 2).sum(0)) + 1e-8
    return num / denom


def l1_loss_from_model_readouts(model):
    """Sum of absolute readout weights across all per-mouse readout heads."""
    total = 0.0
    for m, readout in model.readouts.items():
        if isinstance(readout, nn.Linear):
            total += readout.weight.abs().sum()
        elif isinstance(readout, nn.Sequential):
            total += sum(l.weight.abs().sum() for l in readout if isinstance(l, nn.Linear))
    return total


# Parameter-name fragments the FiLM penalty targets. Restored 2026-09-19 to the original
# definition (archive/benchmark.py:227, recovered verbatim from the project record): the four FiLM
# projections AND the behavioral gain `beta`, WEIGHTS AND BIASES — 2695 params, not 2304. The
# reconstruction had narrowed this to `"weight" in name`, which left the biases and `beta`
# unpenalised. See REVIEW/canonical_model_provenance.md.
_FILM_L1_KEYS = ("film_theta_t", "film_phi_t", "film_theta_s", "film_phi_s", "beta")


def compute_l1_film(model):
    """Mean |w| over the FiLM conditioning and behavioral-gain parameters (weights and biases)."""
    total = 0.0
    count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in _FILM_L1_KEYS):
            total += param.abs().sum()
            count += param.numel()
    return total / count if count > 0 else 0.0


def film_weight_sparsity(model, threshold=1e-3):
    """Fraction of the penalised FiLM parameters below threshold (same set as compute_l1_film)."""
    vals = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in _FILM_L1_KEYS):
            vals.append(param.abs().detach().cpu().numpy().ravel())
    if not vals:
        return None
    all_vals = np.concatenate(vals)
    return (all_vals < threshold).mean()


def sparsity_report(model):
    """Print readout weight sparsity per mouse."""
    for mouse_id, readout in model.readouts.items():
        if isinstance(readout, nn.Linear):
            w = readout.weight.abs().detach().cpu().numpy()
            sparsity = (w < 1e-3).mean()
            print(f"  {mouse_id}: sparsity={sparsity:.3f}, mean_abs={w.mean():.4f}")


def evaluate_foundation_model(model, weight_path, test_ds, device, mouse_id):
    """Run model on test_ds, return (pred, label) as numpy arrays."""
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    # Fix cuDNN RNN backward pass — keep LSTMs in train mode after model.eval()
    for module in model.modules():
        if isinstance(module, nn.LSTM):
            module.train()

    loader = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    preds, labels = [], []
    with torch.no_grad():
        for image, behav_vis, behav_state, spikes, _ in loader:
            image = image.to(device)
            behav_vis = behav_vis.to(device)
            behav_state = behav_state.to(device)
            batch_mouse_ids = [mouse_id] * image.size(0)
            with autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred = model(image, behav_vis, behav_state, batch_mouse_ids)
            preds.append(pred.cpu().numpy())
            labels.append(spikes.numpy())
    return np.concatenate(preds, axis=0), np.concatenate(labels, axis=0)


# ---------------------------------------------------------------------------
# Dataloader builder
# ---------------------------------------------------------------------------

def build_per_mouse_dataloaders(file_ids, args, data_split="train", segment_num=None):
    """
    Build one DataLoader per mouse and return as dict {mouse_id: DataLoader}.

    segment_num controls how many segments to load.  Data is always read from
    the 10-segment directory (the only split we keep on disk).  To train on
    fewer segments (sample-efficiency sweep), pass a smaller segment_num —
    only segments 0..segment_num-1 will be loaded.
    """
    if segment_num is None:
        segment_num = getattr(args, "segment_num_use", 10)

    loaders = {}
    for fid in file_ids:
        ds = ConcatDataset([
            MouseDatasetSegNewBehav(
                file_id=fid,
                segment_num=10,           # always read from the 10-segment dir
                seg_idx=i,
                data_split=data_split,
                vid_type=args.vid_type,
                seq_len=args.seq_len,
                predict_offset=1,
                behav_mode=args.behav_mode,
                normalize_behavior=args.normalize_behavior,
                norm_mode="01",
            )
            for i in range(segment_num)   # but only load this many segments
        ])
        loaders[fid] = torch.utils.data.DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(data_split == "train"),
            num_workers=getattr(args, "num_workers", 0),
            pin_memory=False,
        )
    return loaders


def random_mouse_batch_generator(loaders):
    """Interleave batches from multiple per-mouse loaders in random order."""
    import random
    iterators = {k: iter(v) for k, v in loaders.items()}
    while iterators:
        mouse_id = random.choice(list(iterators.keys()))
        try:
            batch = next(iterators[mouse_id])
            yield mouse_id, batch
        except StopIteration:
            del iterators[mouse_id]


# ---------------------------------------------------------------------------
# Freezing utilities
# ---------------------------------------------------------------------------

def freeze_for_transfer(model, trainable_modules=("readouts",)):
    """
    Freeze all parameters except those whose name contains a key in trainable_modules.
    Call AFTER model.to(device) and BEFORE optimizer creation.
    Returns list of trainable parameters.
    """
    for name, param in model.named_parameters():
        if not any(mod in name for mod in trainable_modules):
            param.requires_grad = False
        else:
            param.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable)
    print(f"[Freeze] Trainable: {n_train:,} / {n_total:,} ({100*n_train/n_total:.2f}%)")
    return trainable


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_model_amp(
    model,
    args,
    device,
    model_name="model",
    lam_l1=0.0,
    lam_l1_attention=0.0,
    weight_decay=0.0,
):
    """
    Train model with AMP (mixed precision).

    Required args attributes:
      file_ids          : list of mouse IDs for DATALOADERS (not architecture)
      segment_num_use   : int, training segments (test always uses 10)
      seq_len           : int
      vid_type          : str
      behav_mode        : str
      normalize_behavior: str or bool
      batch_size        : int
      learning_rate     : float
      epochs            : int
      seed              : int
      freeze_core       : bool
      best_train_path   : str
      best_val_path     : str
      summary_path      : str

    Returns
    -------
    model, train_loss_list, val_loss_list
    """
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # --- Dataloaders ---
    # Training uses variable segment_num_use; validation always uses full 10 segments
    train_loaders = build_per_mouse_dataloaders(
        args.file_ids, args, data_split="train", segment_num=args.segment_num_use
    )
    val_loaders = build_per_mouse_dataloaders(
        args.file_ids, args, data_split="test", segment_num=10
    )

    # --- Freezing ---
    if getattr(args, "freeze_core", False):
        trainable_params = freeze_for_transfer(model, trainable_modules=("readouts",))
    else:
        trainable_params = list(model.parameters())

    # Verify trainable fraction
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable_params)
    print(f"[Config] Trainable fraction: {n_train/n_total:.4f}")

    # --- Optimizer & scheduler ---
    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=weight_decay,
    )
    steps_per_epoch = sum(len(dl) for dl in train_loaders.values())
    scheduler = OneCycleLR(
        optimizer, max_lr=args.learning_rate, total_steps=args.epochs * steps_per_epoch
    )

    best_train_loss = float("inf")
    best_val_loss = float("inf")
    train_loss_list = []
    val_loss_list = []
    ct = 0  # early stopping counter

    for epoch in range(args.epochs):
        model.train()
        # Keep LSTMs in train mode to avoid cuDNN RNN backward pass error
        for module in model.modules():
            if isinstance(module, nn.LSTM):
                module.train()

        epoch_train_loss = 0.0
        epoch_train_loss_l1 = 0.0
        batch_count = 0

        gen = random_mouse_batch_generator(train_loaders)

        for mouse_id, (image, behav_vis, behav_state, spikes, _) in gen:
            image = image.to(device, non_blocking=True)
            behav_vis = behav_vis.to(device, non_blocking=True)
            behav_state = behav_state.to(device, non_blocking=True)
            spikes = spikes.to(device, non_blocking=True)
            batch_mouse_ids = [mouse_id] * image.size(0)

            optimizer.zero_grad()
            with autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred = model(image, behav_vis, behav_state, batch_mouse_ids)
                loss = F.poisson_nll_loss(pred, spikes, reduction="mean", log_input=False)

                if lam_l1 > 0.0:
                    active_mouse = batch_mouse_ids[0]
                    readout = model.readouts[active_mouse]
                    if isinstance(readout, nn.Linear):
                        l1_loss = readout.weight.abs().sum()
                        weight_num = readout.weight.numel()
                    elif isinstance(readout, nn.Sequential):
                        l1_loss = sum(
                            layer.weight.abs().sum()
                            for layer in readout
                            if isinstance(layer, nn.Linear)
                        )
                        weight_num = sum(
                            layer.weight.numel()
                            for layer in readout
                            if isinstance(layer, nn.Linear)
                        )
                    else:
                        raise TypeError(f"Unsupported readout type: {type(readout)}")

                    if "FiLM" in model.__class__.__name__:
                        l1_loss = (lam_l1 * (l1_loss / weight_num)) + (
                            lam_l1_attention * compute_l1_film(model)
                        )
                    else:
                        l1_loss = lam_l1 * (l1_loss / weight_num)

                    loss += l1_loss
                else:
                    l1_loss = 0

                # Additive, model-declared behavioural-bottleneck penalty (see
                # models/FoundationFiLMBehBottleneck_v1.py). Models without the method are
                # untouched, so the canonical path is unchanged.
                if hasattr(model, "behavior_l1"):
                    loss = loss + model.behavior_l1()

            if torch.isnan(loss):
                print(f"[NaN] Skipping batch at epoch {epoch}, mouse {mouse_id}")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            # Proximal step for models with a penalised behavioural bottleneck (exact zeros for
            # lasso / group lasso). No-op for every other model: the canonical path is unchanged.
            if hasattr(model, "prox_step"):
                model.prox_step(scheduler.get_last_lr()[0])

            scheduler.step()

            epoch_train_loss += loss.item()
            epoch_train_loss_l1 += l1_loss if isinstance(l1_loss, float) else l1_loss.item()
            batch_count += 1

        epoch_train_loss /= max(batch_count, 1)
        epoch_train_loss_l1 /= max(batch_count, 1)
        train_loss_list.append(epoch_train_loss)
        print(
            f"Epoch {epoch} | Train L1: {epoch_train_loss_l1:.4f} | Train loss: {epoch_train_loss:.4f}"
        )

        if epoch_train_loss < best_train_loss:
            torch.save(model.state_dict(), args.best_train_path)
            best_train_loss = epoch_train_loss

        # --- Validation ---
        model.eval()
        for module in model.modules():
            if isinstance(module, nn.LSTM):
                module.train()

        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for mouse_id in args.file_ids:
                for image, behav_vis, behav_state, spikes, _ in val_loaders[mouse_id]:
                    image = image.to(device)
                    behav_vis = behav_vis.to(device)
                    behav_state = behav_state.to(device)
                    spikes = spikes.to(device)
                    batch_mouse_ids = [mouse_id] * image.size(0)
                    with autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        pred = model(image, behav_vis, behav_state, batch_mouse_ids)
                        loss = F.poisson_nll_loss(pred, spikes, reduction="mean", log_input=False)
                    val_loss += loss.item()
                    val_count += 1

        val_loss /= max(val_count, 1)
        val_loss_list.append(val_loss)
        print(f"Epoch {epoch} | Val loss: {val_loss:.4f}")

        # FiLM diagnostics
        if "FiLM" in model.__class__.__name__ and (epoch % 5 == 0 or epoch == args.epochs - 1):
            fw_sparsity = film_weight_sparsity(model, threshold=1e-3)
            if fw_sparsity is not None:
                print(f"[Diag] FiLM weight sparsity (<1e-3): {fw_sparsity*100:.1f}%")

        if val_loss < best_val_loss:
            print("Saving best val model...")
            torch.save(model.state_dict(), args.best_val_path)
            best_val_loss = val_loss
            ct = 0
        else:
            ct += 1
            # Patience is 10 by default (the canonical setting). V1TWIN_PATIENCE only
            # overrides it for control runs, e.g. the full-100-epoch run that lets the
            # OneCycle schedule complete instead of stopping mid-ramp. Default = no-op.
            if ct >= int(os.environ.get("V1TWIN_PATIENCE", "10")):
                print("Early stopping triggered.")
                break

    # --- Final evaluation ---
    cor_results = {}
    cor_results_smooth = {}

    for file_id in args.file_ids:
        print(f"Evaluating {file_id}")
        test_ds = ConcatDataset([
            MouseDatasetSegNewBehav(
                file_id=file_id,
                segment_num=10,
                seg_idx=i,
                data_split="test",
                vid_type=args.vid_type,
                seq_len=args.seq_len,
                predict_offset=1,
                behav_mode=args.behav_mode,
                normalize_behavior=args.normalize_behavior,
                norm_mode="01",
            )
            for i in range(10)
        ])
        pred, label = evaluate_foundation_model(
            model, args.best_val_path, test_ds, device, mouse_id=file_id
        )
        cor_array = cor_in_time(pred, label)
        cor_array_smooth = cor_in_time(
            smoothing_with_np_conv(pred), smoothing_with_np_conv(label)
        )
        cor_results[file_id] = cor_array
        cor_results_smooth[file_id] = cor_array_smooth
        print(f"{file_id} | Mean Corr: {np.mean(cor_array):.3f} ± {np.std(cor_array):.3f}")
        print(f"{file_id} | Mean Corr (smooth): {np.mean(cor_array_smooth):.3f} ± {np.std(cor_array_smooth):.3f}")

    all_raw_vals = np.concatenate([cor_results[fid].ravel() for fid in args.file_ids])
    all_smooth_vals = np.concatenate([cor_results_smooth[fid].ravel() for fid in args.file_ids])
    mean_raw_flat = all_raw_vals.mean()
    mean_smooth_flat = all_smooth_vals.mean()
    print(f"Global mean (raw): {mean_raw_flat:.4f}")
    print(f"Global mean (smooth): {mean_smooth_flat:.4f}")

    print("\n=== Sparsity Report (Final Readout Weights) ===")
    sparsity_report(model)

    training_summary = {
        "model_name": model_name,
        "args": vars(args),
        "train_loss": train_loss_list,
        "val_loss": val_loss_list,
        "correlation_raw": cor_results,
        "correlation_smooth": cor_results_smooth,
        "mean_correlation_raw": mean_raw_flat,
        "mean_correlation_smooth": mean_smooth_flat,
    }
    with open(args.summary_path, "wb") as f:
        pickle.dump(training_summary, f)

    return model, train_loss_list, val_loss_list
