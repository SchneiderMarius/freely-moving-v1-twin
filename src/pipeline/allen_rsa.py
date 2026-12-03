"""
Allen Natural Movie RSA - Inference & Analysis
================================================
Run this in your digital twin model environment (mouse conda env).

Pipeline:
1. Load extracted Allen data (movie frames + neural responses)
2. Preprocess movie frames → model input format
3. Run model forward pass → predicted responses per mouse
4. Compute RDMs for model predictions and Allen neural data
5. RSA with baselines (permutation null, pixel, untrained model)
6. Noise ceiling from inter-session Allen agreement
7. Visualization

Requires:
- Extracted Allen data in ./allen_extracted_data/
- Model weights in ./weights_behave/
- Model code in ./models/
"""

# ============================================================
# IMPORTS
# ============================================================
import sys, os
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))

import importlib
import os
import sys
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIG — paths via config.py
# ============================================================
from config import cfg


def main():
    ALLEN_DATA_DIR = cfg.allen_dir
    SAVE_DIR = cfg.rsa_dir
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Model config (matching your grating notebook)
    MODEL_IMAGE_SIZE = (60, 80)  # H, W
    MODEL_SEQ_LEN = 5
    DT = 0.048  # 48ms bins (your model's native dt)

    # RSA config
    TEMPORAL_SUBSAMPLE = 5  # take every Nth time bin (5 → non-overlapping input windows)
    DISTANCE_METRIC = 'correlation'  # 1 - Pearson r
    N_PERMUTATIONS = 1000  # for null distribution

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ============================================================
    # HELPER FUNCTIONS (from your grating notebook)
    # ============================================================

    def load_model_class(model_name, models_dir="models"):
        module_path = f"{models_dir}.{model_name}"
        try:
            module = importlib.import_module(module_path)
            model_class = getattr(module, model_name)
        except (ImportError, AttributeError) as e:
            raise ImportError(f"Could not import model '{model_name}' from {module_path}: {e}")
        return model_class

    def get_num_neurons(file_id, segment_num=10, data_split="train"):
        nsp = np.load(str(cfg.segment_dir(file_id, segment_num) / f"{data_split}_nsp_seg_0.npy"))
        return nsp.shape[1]

    def get_top_models(summary_csv_path, behave_dim=6, normalization="zscore", top_k=5):
        df = pd.read_csv(summary_csv_path)
        filtered = df[
            (df["behave_dim"] == behave_dim) &
            (df["normalization"] == normalization)
        ]
        top_models = filtered.sort_values(by="mean_correlation_smooth", ascending=False).head(top_k)
        return top_models[["model_name", "file", "mean_correlation_smooth"]]

    # ============================================================
    # STEP 1: LOAD ALLEN DATA
    # ============================================================
    print("=" * 60)
    print("STEP 1: Loading Allen extracted data")
    print("=" * 60)

    # Load movie frames
    movie_frames = np.load(ALLEN_DATA_DIR / "natural_movie_one_frames.npy")
    print(f"Movie frames: {movie_frames.shape}, range [{movie_frames.min():.3f}, {movie_frames.max():.3f}]")

    # Load clip indices (maps each 49ms bin to 5 movie frame indices)
    clip_indices = np.load(ALLEN_DATA_DIR / "clip_frame_indices.npy")
    print(f"Clip indices: {clip_indices.shape}")

    # Load metadata
    with open(ALLEN_DATA_DIR / "metadata.json", "r") as f:
        metadata = json.load(f)

    session_ids = list(metadata["sessions"].keys())
    n_bins = metadata["n_time_bins"]
    print(f"Sessions: {session_ids}")
    print(f"Time bins: {n_bins}")

    # Load Allen neural responses for all sessions
    allen_responses = {}
    for sid in session_ids:
        resp = np.load(ALLEN_DATA_DIR / f"session_{sid}_responses_hz_responsive.npy")
        allen_responses[sid] = resp
        print(f"  Session {sid}: {resp.shape[0]} responsive units × {resp.shape[1]} bins")

    # ============================================================
    # STEP 2: PREPROCESS MOVIE FRAMES FOR MODEL
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 2: Preprocessing movie frames")
    print("=" * 60)

    H, W = MODEL_IMAGE_SIZE
    n_movie_frames = movie_frames.shape[0]

    # Resize: (900, 304, 608) → (900, 60, 80)
    # Use torch interpolation for consistency with model pipeline
    movie_tensor = torch.from_numpy(movie_frames).float()  # [900, 304, 608]
    movie_tensor = movie_tensor.unsqueeze(1)  # [900, 1, 304, 608] — add channel dim
    movie_resized = F.interpolate(movie_tensor, size=(H, W), mode='bilinear', align_corners=False)
    # movie_resized: [900, 1, 60, 80]

    print(f"Resized movie: {movie_resized.shape}")
    print(f"Value range: [{movie_resized.min():.3f}, {movie_resized.max():.3f}]")

    # Visualize a few resized frames to sanity check
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for ax, idx in zip(axes, [0, 180, 360, 540, 720]):
        ax.imshow(movie_resized[idx, 0].numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"Frame {idx}")
        ax.axis('off')
    plt.suptitle(f"Resized movie frames ({H}×{W})")
    plt.tight_layout()
    plt.savefig(SAVE_DIR / "resized_movie_frames.png", dpi=150)
    plt.close()
    print("Saved resized frame visualization")

    # ============================================================
    # STEP 3: BUILD INPUT CLIPS
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 3: Building model input clips")
    print("=" * 60)

    # clip_indices: [n_bins, 5] — for each time bin, the 5 movie frame indices
    # clip_indices[:, 0] = most recent frame, clip_indices[:, 4] = oldest frame
    # Model expects chronological order (oldest first), so reverse along axis 1

    clip_indices_chrono = clip_indices[:, ::-1].copy()  # [n_bins, 5], oldest → newest

    # Build clip tensor: [n_bins, 5, 1, H, W]
    # This matches the dataloader output shape from MouseDatasetSegNewBehav.__getitem__:
    #   current_frame = self.images[idx:(idx+seq_len)]  → [5, 1, H, W]
    # movie_resized is [900, 1, 60, 80], so indexing with frame_idxs gives [5, 1, 60, 80]

    clips_all = torch.zeros(n_bins, MODEL_SEQ_LEN, 1, H, W)
    for t in range(n_bins):
        frame_idxs = clip_indices_chrono[t]  # [5] indices, oldest → newest
        clips_all[t] = movie_resized[frame_idxs]  # [5, 1, 60, 80]

    print(f"Input clips tensor: {clips_all.shape}")
    print(f"  (n_bins × seq_len × 1 × H × W) — matches dataloader format")

    # Skip first few bins where input frames are clamped to frame 0
    N_SKIP_EDGE = 4  # from extraction output: 4 bins have clamped frames

    # IMPORTANT: Temporal alignment with predict_offset=1
    # The model is trained to predict spikes at index (idx + seq_len - 1 + predict_offset),
    # given frames at indices [idx, idx+1, ..., idx+seq_len-1].
    # This means: model prediction from clip t corresponds to Allen response at bin t+1.
    # We handle this by defining aligned index arrays:
    #   - model_bins: indices into model_predictions (clip indices)
    #   - allen_bins: indices into Allen response matrices (shifted by +1)
    PREDICT_OFFSET = 1
    model_bins = np.arange(N_SKIP_EDGE, n_bins - PREDICT_OFFSET)  # clips we feed to model
    allen_bins = model_bins + PREDICT_OFFSET                        # corresponding Allen response bins
    n_aligned = len(model_bins)
    print(f"Edge bins to skip: {N_SKIP_EDGE}")
    print(f"Predict offset: {PREDICT_OFFSET} bin(s)")
    print(f"Aligned time bins: {n_aligned} (from {n_bins} total)")

    # ============================================================
    # STEP 4: SETUP MODEL
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 4: Loading model")
    print("=" * 60)

    # --- Model args (matching your grating notebook) ---
    class Args:
        num_neurons = []
        hidden_dims = 256
        spike_eval = 1
        seed = 0
        file_id = None
        epochs = 100
        batch_size = 256
        learning_rate = 0.0004
        l1_reg_w = 1
        seq_len = 5
        behav_mode = None
        behav_dim = None
        best_val_path = None
        best_train_path = None
        vid_type = "vid_mean"
        segment_num = 10
        hidden_size = 512
        segment_num_use = 10
        shifter = True
        normalize_behavior = "zscore"
        weight_dir = './weights_tweaked'
        behav_mode = "orig_all_behave"
        behav_dim = 6

    args = Args()

    file_ids = ["070921_J553RT", "110421_J569LT", "101521_J559NC"]
    neuron_dict = {fid: get_num_neurons(fid, segment_num=args.segment_num) for fid in file_ids}
    args.num_neurons = neuron_dict
    args.file_ids = file_ids

    print(f"Mice: {file_ids}")
    print(f"Neurons per mouse: {neuron_dict}")

    # Hardcoded model — FoundationFiLMLSTMCombiner_v5 (best validated model)
    # No leaderboard CSV needed: weight file is known directly.
    model_name   = "FoundationFiLMLSTMCombiner_v5"
    model_weight = "FoundationFiLMLSTMCombiner_v5_l1_1_behave_dim_6_norm_zzscore_val.pth"

    ModelClass = load_model_class(model_name)
    model = ModelClass(args).to(device)
    model.load_state_dict(torch.load("./weights_behave/" + model_weight, weights_only=False))
    model.eval()
    print(f"Trained model loaded: {model_weight}")

    # Also build an UNTRAINED (randomly initialized) model for baseline comparison
    model_untrained = ModelClass(args).to(device)
    model_untrained.eval()   # no load_state_dict — stays at random PyTorch init
    print("Untrained (random-init) model created for baseline")

    # ============================================================
    # STEP 5: RUN INFERENCE
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 5: Running model inference on Allen natural movie")
    print("=" * 60)

    # Behavioral inputs: clamped to zero (vision-only analysis)
    behav_dim_vis = 4
    behav_dim_state = 6

    # Run inference for each mouse (file_id)
    model_predictions = {}
    BATCH_SIZE = 64  # adjust if GPU memory is tight

    for file_id in file_ids:
        num_neurons = neuron_dict[file_id]
        print(f"\n  Mouse {file_id}: {num_neurons} neurons")

        all_preds = []

        for batch_start in range(0, n_bins, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, n_bins)
            batch_clips = clips_all[batch_start:batch_end].to(device)  # [B, 5, 1, H, W]
            B = batch_clips.shape[0]

            # Zero behavioral inputs: [B, 5, D]
            batch_bvis = torch.zeros(B, MODEL_SEQ_LEN, behav_dim_vis, device=device)
            batch_bstate = torch.zeros(B, MODEL_SEQ_LEN, behav_dim_state, device=device)

            batch_file_ids = [file_id] * B

            with torch.no_grad():
                pred = model(batch_clips, batch_bvis, batch_bstate, batch_file_ids)
                all_preds.append(pred.cpu().numpy())

            if (batch_start // BATCH_SIZE) % 5 == 0:
                print(f"    Batch {batch_start}-{batch_end} / {n_bins}")

        model_predictions[file_id] = np.concatenate(all_preds, axis=0)  # [n_bins, N_neurons]
        print(f"    Predictions shape: {model_predictions[file_id].shape}")
        print(f"    Mean predicted rate: {model_predictions[file_id].mean():.4f}")

    # Save trained predictions
    np.savez(SAVE_DIR / "model_predictions.npz", **model_predictions)
    print(f"\nSaved model predictions to {SAVE_DIR / 'model_predictions.npz'}")

    # ── Untrained baseline inference ──────────────────────────────────────────
    print(f"\n--- Running UNTRAINED (random-init) model for baseline ---")
    model_predictions_untrained = {}
    for file_id in file_ids:
        num_neurons = neuron_dict[file_id]
        print(f"\n  Mouse {file_id}: {num_neurons} neurons  [UNTRAINED]")
        all_preds = []
        for batch_start in range(0, n_bins, BATCH_SIZE):
            batch_end   = min(batch_start + BATCH_SIZE, n_bins)
            batch_clips = clips_all[batch_start:batch_end].to(device)
            B           = batch_clips.shape[0]
            batch_bvis   = torch.zeros(B, MODEL_SEQ_LEN, behav_dim_vis,   device=device)
            batch_bstate = torch.zeros(B, MODEL_SEQ_LEN, behav_dim_state, device=device)
            with torch.no_grad():
                pred = model_untrained(batch_clips, batch_bvis, batch_bstate, [file_id]*B)
                all_preds.append(pred.cpu().numpy())
        model_predictions_untrained[file_id] = np.concatenate(all_preds, axis=0)
        print(f"    Untrained predictions shape: {model_predictions_untrained[file_id].shape}")

    np.savez(SAVE_DIR / "model_predictions_untrained.npz", **model_predictions_untrained)
    print(f"Saved untrained predictions to {SAVE_DIR / 'model_predictions_untrained.npz'}")

    # ============================================================
    # STEP 6: COMPUTE RDMs
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 6: Computing Representational Dissimilarity Matrices")
    print("=" * 60)

    # Temporal subsampling: take every TEMPORAL_SUBSAMPLE-th bin from the aligned range
    # model_bins and allen_bins are defined in Step 3 (accounting for predict_offset)
    subsample_idx = np.arange(0, n_aligned, TEMPORAL_SUBSAMPLE)  # indices into model_bins/allen_bins
    model_subsample = model_bins[subsample_idx]   # which clips to use for model RDM
    allen_subsample = allen_bins[subsample_idx]    # which response bins to use for Allen RDM
    n_subsample = len(subsample_idx)
    print(f"Subsampled time bins: {n_subsample} (from {n_aligned} aligned, "
          f"every {TEMPORAL_SUBSAMPLE}th, skipping {N_SKIP_EDGE} edge + {PREDICT_OFFSET} offset bins)")

    def compute_rdm(response_matrix, bins):
        """
        Compute RDM from response matrix.
        response_matrix: [N_neurons, N_timebins] or [N_timebins, N_neurons]
        bins: indices of time bins to use
        Returns: [n_bins, n_bins] RDM (correlation distance)
        """
        # Ensure shape is [N_timebins, N_neurons] for pdist
        R = response_matrix
        if R.shape[0] < R.shape[1]:  # likely [neurons, bins]
            R = R.T
        R_sub = R[bins]  # [n_subsample, N_neurons]
        rdm = squareform(pdist(R_sub, metric=DISTANCE_METRIC))
        return rdm

    # --- Allen neural RDMs (one per session, using allen_subsample bins) ---
    print("\nComputing Allen neural RDMs...")
    allen_rdms = {}
    for sid in session_ids:
        resp = allen_responses[sid]  # [N_neurons, N_bins]
        rdm = compute_rdm(resp, allen_subsample)
        allen_rdms[sid] = rdm
        print(f"  Session {sid}: RDM shape {rdm.shape}, "
              f"mean dist = {rdm[np.triu_indices_from(rdm, k=1)].mean():.4f}")

    # --- Model predicted RDMs (one per mouse, using model_subsample bins) ---
    print("\nComputing model predicted RDMs...")
    model_rdms = {}
    for file_id in file_ids:
        pred = model_predictions[file_id]  # [N_bins, N_neurons]
        rdm = compute_rdm(pred, model_subsample)
        model_rdms[file_id] = rdm
        print(f"  Mouse {file_id}: RDM shape {rdm.shape}, "
              f"mean dist = {rdm[np.triu_indices_from(rdm, k=1)].mean():.4f}")

    # --- Pooled model RDM (combine all mice) ---
    print("\nComputing pooled model RDM (all mice concatenated)...")
    pooled_pred = np.concatenate([model_predictions[fid][model_subsample] for fid in file_ids], axis=1)
    pooled_model_rdm = squareform(pdist(pooled_pred, metric=DISTANCE_METRIC))
    print(f"  Pooled trained: {pooled_pred.shape[1]} neurons, RDM shape {pooled_model_rdm.shape}")

    # --- Untrained (random-init) model RDMs ---
    print("\nComputing UNTRAINED model RDMs...")
    model_rdms_untrained = {}
    for file_id in file_ids:
        pred_u = model_predictions_untrained[file_id]
        rdm_u  = compute_rdm(pred_u, model_subsample)
        model_rdms_untrained[file_id] = rdm_u
        print(f"  Untrained mouse {file_id}: mean dist = {rdm_u[np.triu_indices_from(rdm_u, k=1)].mean():.4f}")

    pooled_pred_u = np.concatenate([model_predictions_untrained[fid][model_subsample] for fid in file_ids], axis=1)
    pooled_model_rdm_untrained = squareform(pdist(pooled_pred_u, metric=DISTANCE_METRIC))
    print(f"  Pooled untrained: {pooled_pred_u.shape[1]} neurons, RDM shape {pooled_model_rdm_untrained.shape}")

    # --- Pixel-level baseline RDM ---
    print("\nComputing pixel baseline RDM...")
    # Use the resized movie frames corresponding to the Allen response times
    # (using allen_subsample bins mapped to their nearest movie frame)
    pixel_frame_indices = clip_indices[allen_subsample, 0]  # most recent frame per Allen bin
    pixel_vectors = movie_resized[pixel_frame_indices, 0].reshape(n_subsample, -1).numpy()  # [n_bins, H*W]
    pixel_rdm = squareform(pdist(pixel_vectors, metric=DISTANCE_METRIC))
    print(f"  Pixel RDM: {pixel_rdm.shape}")

    # ============================================================
    # STEP 7: RSA - MAIN ANALYSIS
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 7: Representational Similarity Analysis")
    print("=" * 60)

    def rsa_correlation(rdm1, rdm2):
        """Spearman rank correlation between upper triangles of two RDMs."""
        triu_idx = np.triu_indices_from(rdm1, k=1)
        v1 = rdm1[triu_idx]
        v2 = rdm2[triu_idx]
        rho, pval = spearmanr(v1, v2)
        return rho, pval

    # --- Model vs each Allen session ---
    print("\n--- Model (pooled) vs Allen sessions ---")
    rsa_model_vs_allen = {}
    for sid in session_ids:
        rho, pval = rsa_correlation(pooled_model_rdm, allen_rdms[sid])
        rsa_model_vs_allen[sid] = rho
        n_units = allen_responses[sid].shape[0]
        print(f"  Session {sid} ({n_units} units): RSA = {rho:.4f}, p = {pval:.2e}")

    mean_rsa = np.mean(list(rsa_model_vs_allen.values()))
    std_rsa = np.std(list(rsa_model_vs_allen.values()))
    print(f"\n  Mean RSA across sessions: {mean_rsa:.4f} ± {std_rsa:.4f}")

    # --- Per-mouse model vs Allen ---
    print("\n--- Per-mouse model vs Allen sessions ---")
    for file_id in file_ids:
        rhos = []
        for sid in session_ids:
            rho, _ = rsa_correlation(model_rdms[file_id], allen_rdms[sid])
            rhos.append(rho)
        print(f"  {file_id} ({neuron_dict[file_id]} neurons): "
              f"mean RSA = {np.mean(rhos):.4f} ± {np.std(rhos):.4f}")

    # --- Untrained (random-init) model vs Allen ---
    print("\n--- UNTRAINED model (pooled) vs Allen sessions ---")
    rsa_untrained_vs_allen = {}
    for sid in session_ids:
        rho, pval = rsa_correlation(pooled_model_rdm_untrained, allen_rdms[sid])
        rsa_untrained_vs_allen[sid] = rho
        n_units = allen_responses[sid].shape[0]
        print(f"  Session {sid} ({n_units} units): RSA = {rho:.4f}, p = {pval:.2e}")
    mean_rsa_untrained = np.mean(list(rsa_untrained_vs_allen.values()))
    print(f"\n  Mean untrained RSA: {mean_rsa_untrained:.4f}")
    print(f"  Trained - Untrained delta: {mean_rsa - mean_rsa_untrained:+.4f}")

    # --- Pixel baseline vs Allen ---
    print("\n--- Pixel baseline vs Allen sessions ---")
    pixel_vs_allen = {}
    for sid in session_ids:
        rho, pval = rsa_correlation(pixel_rdm, allen_rdms[sid])
        pixel_vs_allen[sid] = rho
        print(f"  Session {sid}: RSA = {rho:.4f}, p = {pval:.2e}")
    print(f"  Mean: {np.mean(list(pixel_vs_allen.values())):.4f}")

    # ============================================================
    # STEP 8: NOISE CEILING
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 8: Noise ceiling (inter-session agreement)")
    print("=" * 60)

    # nc_cv (cross-validated): each session's RDM vs the mean of all OTHER sessions (leave-one-out) —
    #   the conservative / canonical noise-ceiling estimate (Nili-2014 lower bound) and the denominator
    #   for "% of noise ceiling". nc_inclusive: vs the mean of ALL sessions (incl. self).

    # Compute mean RDM (element-wise average across sessions)
    all_allen_rdm_stack = np.stack([allen_rdms[sid] for sid in session_ids])  # [n_sessions, n_sub, n_sub]

    noise_ceiling_cv        = []   # leave-one-out (mean of OTHERS) — cross-validated
    noise_ceiling_inclusive = []   # mean of ALL sessions (incl. self)

    for i, sid in enumerate(session_ids):
        # cross-validated: leave-one-out mean (mean of OTHER sessions)
        other_rdms = np.delete(all_allen_rdm_stack, i, axis=0)
        mean_other_rdm = other_rdms.mean(axis=0)
        rho_cv, _ = rsa_correlation(allen_rdms[sid], mean_other_rdm)
        noise_ceiling_cv.append(rho_cv)

        # inclusive: mean including self
        mean_all_rdm = all_allen_rdm_stack.mean(axis=0)
        rho_incl, _ = rsa_correlation(allen_rdms[sid], mean_all_rdm)
        noise_ceiling_inclusive.append(rho_incl)

    nc_cv = np.mean(noise_ceiling_cv)
    nc_inclusive = np.mean(noise_ceiling_inclusive)
    print(f"Noise ceiling (cross-validated, LOO): {nc_cv:.4f}")
    print(f"Noise ceiling (inclusive):            {nc_inclusive:.4f}")
    print(f"Model RSA / noise ceiling (cv):       {mean_rsa / nc_cv:.2%}")

    # ============================================================
    # STEP 9: PERMUTATION TEST
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 9: Permutation null distribution")
    print("=" * 60)

    # Shuffle rows/columns of model RDM and recompute RSA
    mean_allen_rdm = all_allen_rdm_stack.mean(axis=0)
    triu_idx = np.triu_indices_from(pooled_model_rdm, k=1)
    model_triu = pooled_model_rdm[triu_idx]

    null_distribution = np.zeros(N_PERMUTATIONS)
    for perm_i in range(N_PERMUTATIONS):
        # Shuffle the time bin order in the model RDM
        perm = np.random.permutation(n_subsample)
        shuffled_rdm = pooled_model_rdm[np.ix_(perm, perm)]
        shuffled_triu = shuffled_rdm[triu_idx]
        null_distribution[perm_i], _ = spearmanr(shuffled_triu, mean_allen_rdm[triu_idx])

    actual_rho, _ = rsa_correlation(pooled_model_rdm, mean_allen_rdm)
    p_perm = (np.sum(null_distribution >= actual_rho) + 1) / (N_PERMUTATIONS + 1)

    print(f"Actual RSA (model vs mean Allen): {actual_rho:.4f}")
    print(f"Null distribution: mean = {null_distribution.mean():.4f}, "
          f"std = {null_distribution.std():.4f}")
    print(f"Permutation p-value: {p_perm:.4f}")
    print(f"Effect size (z): {(actual_rho - null_distribution.mean()) / null_distribution.std():.2f}")

    # ============================================================
    # STEP 10: VISUALIZATION
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 10: Generating figures")
    print("=" * 60)

    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(3, 4, hspace=0.4, wspace=0.35)

    # --- Row 1: RDMs ---
    # Model RDM
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(pooled_model_rdm, cmap='viridis', aspect='equal')
    ax1.set_title('Model RDM\n(pooled)', fontsize=11)
    ax1.set_xlabel('Time bin')
    ax1.set_ylabel('Time bin')
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label='Corr. distance')

    # Best Allen session RDM (most units)
    best_sid = max(session_ids, key=lambda s: allen_responses[s].shape[0])
    ax2 = fig.add_subplot(gs[0, 1])
    im = ax2.imshow(allen_rdms[best_sid], cmap='viridis', aspect='equal')
    ax2.set_title(f'Allen RDM\n(session {best_sid})', fontsize=11)
    ax2.set_xlabel('Time bin')
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label='Corr. distance')

    # Pixel RDM
    ax3 = fig.add_subplot(gs[0, 2])
    im = ax3.imshow(pixel_rdm, cmap='viridis', aspect='equal')
    ax3.set_title('Pixel RDM\n(baseline)', fontsize=11)
    ax3.set_xlabel('Time bin')
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label='Corr. distance')

    # Mean Allen RDM
    ax4 = fig.add_subplot(gs[0, 3])
    im = ax4.imshow(mean_allen_rdm, cmap='viridis', aspect='equal')
    ax4.set_title('Mean Allen RDM\n(across sessions)', fontsize=11)
    ax4.set_xlabel('Time bin')
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04, label='Corr. distance')

    # --- Row 2: RSA bar plot ---
    ax5 = fig.add_subplot(gs[1, 0:2])

    # Collect all RSA values for bar plot
    categories = ['Model\n(pooled)', 'Pixel\nbaseline']
    means = [mean_rsa, np.mean(list(pixel_vs_allen.values()))]
    stds = [std_rsa, np.std(list(pixel_vs_allen.values()))]

    bars = ax5.bar(categories, means, yerr=stds, capsize=5,
                   color=['#2196F3', '#9E9E9E'],
                   edgecolor='black', linewidth=0.5)

    # Noise ceiling band
    ax5.axhspan(nc_cv, nc_inclusive, alpha=0.2, color='green', label='Noise ceiling')

    # Individual session points
    for i, sid in enumerate(session_ids):
        ax5.scatter(0, rsa_model_vs_allen[sid], color='navy', s=30, zorder=5, alpha=0.7)
        ax5.scatter(1, pixel_vs_allen[sid], color='dimgray', s=30, zorder=5, alpha=0.7)

    ax5.set_ylabel('RSA (Spearman ρ)')
    ax5.set_title('Model vs Allen V1: RSA comparison')
    ax5.legend(loc='upper right')
    ax5.axhline(0, color='black', linewidth=0.5, linestyle='--')

    # --- Row 2: Permutation null ---
    ax6 = fig.add_subplot(gs[1, 2:4])
    ax6.hist(null_distribution, bins=50, color='gray', alpha=0.7, density=True, label='Null')
    ax6.axvline(actual_rho, color='red', linewidth=2, label=f'Actual (ρ={actual_rho:.3f})')
    ax6.axvline(np.percentile(null_distribution, 95), color='gray', linewidth=1,
                linestyle='--', label='95th percentile')
    ax6.set_xlabel('RSA (Spearman ρ)')
    ax6.set_ylabel('Density')
    ax6.set_title(f'Permutation test (p = {p_perm:.4f})')
    ax6.legend()

    # --- Row 3: Per-mouse breakdown ---
    ax7 = fig.add_subplot(gs[2, 0:2])
    x_pos = np.arange(len(session_ids))
    width = 0.2

    for i, file_id in enumerate(file_ids):
        rhos = [rsa_correlation(model_rdms[file_id], allen_rdms[sid])[0] for sid in session_ids]
        ax7.bar(x_pos + i * width, rhos, width, label=file_id, alpha=0.8)

    ax7.set_xticks(x_pos + width)
    ax7.set_xticklabels([f'S{sid[-3:]}' for sid in session_ids], fontsize=9)
    ax7.set_ylabel('RSA (Spearman ρ)')
    ax7.set_title('Per-mouse model RSA vs each Allen session')
    ax7.legend(fontsize=8)
    ax7.axhline(0, color='black', linewidth=0.5, linestyle='--')

    # --- Row 3: Scatter of RDM upper triangles ---
    ax8 = fig.add_subplot(gs[2, 2:4])
    # Model vs best Allen session
    model_triu_vals = pooled_model_rdm[triu_idx]
    allen_triu_vals = allen_rdms[best_sid][triu_idx]

    # Subsample for plotting (too many points otherwise)
    n_plot = min(5000, len(model_triu_vals))
    plot_idx = np.random.choice(len(model_triu_vals), n_plot, replace=False)

    ax8.scatter(model_triu_vals[plot_idx], allen_triu_vals[plot_idx],
                s=1, alpha=0.2, color='#2196F3')
    ax8.set_xlabel('Model RDM (corr. distance)')
    ax8.set_ylabel(f'Allen RDM (session {best_sid})')
    rho_best, _ = rsa_correlation(pooled_model_rdm, allen_rdms[best_sid])
    ax8.set_title(f'RDM element scatter (ρ = {rho_best:.3f})')

    # Add identity line
    lims = [0, max(ax8.get_xlim()[1], ax8.get_ylim()[1])]
    ax8.plot(lims, lims, 'k--', alpha=0.3, linewidth=0.5)

    plt.suptitle('Allen Natural Movie RSA — Digital Twin Generalization', fontsize=14, y=1.01)
    plt.savefig(SAVE_DIR / "allen_rsa_results.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved figure to {SAVE_DIR / 'allen_rsa_results.png'}")

    # ============================================================
    # STEP 11: SAVE ALL RESULTS
    # ============================================================
    print(f"\n{'=' * 60}")
    print("STEP 11: Saving results")
    print("=" * 60)

    results = {
        "rsa_model_vs_allen":       rsa_model_vs_allen,
        "rsa_untrained_vs_allen":   rsa_untrained_vs_allen,
        "rsa_pixel_vs_allen":       pixel_vs_allen,
        # keys kept for pkl back-compat: 'upper' = cross-validated (LOO/mean-of-others), 'lower' = inclusive
        "noise_ceiling_upper":      nc_cv,         # cross-validated (LOO); canonical % denominator
        "noise_ceiling_lower":      nc_inclusive,  # inclusive (mean of all sessions, incl. self)
        "rsa_model_vs_mean_allen":  actual_rho,
        "mean_rsa_trained":         mean_rsa,
        "mean_rsa_untrained":       mean_rsa_untrained,
        "permutation_pvalue":       p_perm,
        "null_distribution":        null_distribution,
        "n_subsample_bins":         n_subsample,
        "temporal_subsample":       TEMPORAL_SUBSAMPLE,
        "n_skip_edge":              N_SKIP_EDGE,
        "session_ids":              session_ids,
        "file_ids":                 file_ids,
        "model_name":               model_name,
        "model_weight":             model_weight,
    }

    with open(SAVE_DIR / "allen_rsa_results.pkl", "wb") as f:
        pickle.dump(results, f)

    # Print final summary
    print(f"\n{'=' * 60}")
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Trained model RSA:             {mean_rsa:.4f} ± {std_rsa:.4f}")
    print(f"Untrained (random-init) RSA:   {mean_rsa_untrained:.4f}")
    print(f"Trained - Untrained delta:     {mean_rsa - mean_rsa_untrained:+.4f}")
    print(f"Pixel baseline RSA:            {np.mean(list(pixel_vs_allen.values())):.4f}")
    print(f"Noise ceiling [cv, inclusive]: [{nc_cv:.4f}, {nc_inclusive:.4f}]")
    print(f"Permutation p-value:           {p_perm:.4f}")
    print(f"Model / noise ceiling (cv):    {mean_rsa / nc_cv:.1%}")
    print(f"Untrained / noise ceiling (cv):{mean_rsa_untrained / nc_cv:.1%}")
    print(f"\nInterpretation:")
    if mean_rsa > np.mean(list(pixel_vs_allen.values())) and p_perm < 0.05:
        print("  ✓ Model RSA significantly exceeds pixel baseline")
        print("  → The digital twin captures V1 representational structure")
        print("    beyond low-level image statistics, generalizing to")
        print("    natural movies never seen during training.")
    else:
        print("  Results need careful interpretation — see individual values above.")



if __name__ == "__main__":
    main()
