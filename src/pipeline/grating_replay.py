"""
grating_replay.py  —  Pipeline 4: Drifting grating replay
==========================================================
Two parts:
  A. Plot training data behavioral distributions + identify 90th-percentile
     behavioral states for clamped replay (Fig 3).
  B. Run drifting grating stimulus through the model under clamped behavioral
     states and collect neural responses.

Grating parameters (from FigureS1 notebook — same settings for Fig 3)
-----------------------------------------------------------------------
  orientations:   np.arange(0, 360, 5)   degrees (72 orientations)
  spatial_freqs:  [2, 4, 8]              cycles/degree
  temporal_freq:  2                       Hz
  contrast:       0.8
  grating_frames: 35                      frames at 48ms = 1.68s per stimulus
  blank_frames:   0
  image_size:     (60, 80)               H × W pixels
  deg_per_px:     120.0 / 80 = 1.5      degrees per pixel

Behavioral states for clamping
--------------------------------
  Determined from 90th percentile of training data distribution.
  Default states: stationary (speed < 10th pct) and locomoting (speed > 90th pct).
  Head pitch states: head-down (pitch < 10th pct) vs head-up (pitch > 90th pct).

  These are the four states needed for Fig 3:
    1. stationary_low_pitch  (stationary + head down)
    2. stationary_high_pitch (stationary + head up)
    3. locomoting_low_pitch  (running + head down)
    4. locomoting_high_pitch (running + head up)
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, ConcatDataset


# ============================================================
# CONFIGURE — paths via config.py
# ============================================================
from config import cfg
from src.config_no_shifter import cfg_ns as _cfg_ns

DATA_ROOT   = str(cfg.data_root)
WEIGHT_DIR  = str(cfg.weights_dir)
RESULTS_DIR = str(cfg.grating_dir)
MODEL_NAME  = "FoundationFiLMLSTMCombiner_v5"
FILE_IDS    = cfg.FILE_IDS

# Grating params (confirmed from FigureS1 notebook — full dense grid)
ORIENTATIONS   = np.arange(0, 360, 5)                             # 72 orientations
SPATIAL_FREQS  = cfg.SPATIAL_FREQS                                 # [0,1,2,4,8,12,16,24,32] cpd
TEMPORAL_FREQ  = cfg.TEMPORAL_FREQ                                 # 2 Hz
CONTRASTS      = cfg.CONTRASTS                                     # 8 levels 0..1 (linear)
# --logcontrast override (see __main__). The default grid is LINEAR in 0..1, which places only
# two samples below 30% contrast — exactly where the Naka-Rushton exponent n is determined.
# Niell & Stryker (2008) used 6.25/12.5/25/50/100%, Atallah et al. (2012) eight levels
# logarithmically spanning 1-100%. This alternative grid matches that convention so the fitted
# exponents can be compared with the literature. Selected only via the CLI flag; the default
# path and all existing output filenames are unchanged.
# 0 + 12 levels log-spaced 1-100%: a superset-density of Atallah's 8 log levels, 3 of them < 5%.
CONTRASTS_LOG  = [0.0] + [round(float(c), 4) for c in np.logspace(-2.0, 0.0, 12)]
# The log-contrast scan feeds only the CRF fit, so it trades orientation density for contrast
# density: 24 directions (15 deg; Atallah used 12) instead of 72. Preferred direction is at most
# 7.5 deg off, well inside the ~40 deg HWHM of these cells.
ORIENTATIONS_LOGC = np.arange(0, 360, 15)                          # 24 directions
FNAME_SUFFIX   = ""    # set to "_logC" by --logcontrast so nothing is overwritten
# The behavior modes use one moderate, non-saturating contrast. Pinned to a literal so it
# stays 0.714 when --logcontrast swaps the grid (CONTRASTS[5] would otherwise become 0.215).
COARSE_CONTRAST = cfg.CONTRASTS[5]                                 # 0.714, grid-independent
GRATING_FRAMES = cfg.GRATING_FRAMES                                # 35 (1.68s)
DT             = cfg.DT                                            # 0.048s
IMAGE_SIZE     = cfg.IMAGE_SIZE                                    # (60, 80)
DEG_PER_PX     = cfg.DEG_PER_PX                                   # 1.5
# ============================================================


# ===========================================================
# PART A: Behavioral distribution analysis
# ===========================================================

def load_all_behavior(file_ids, data_root=DATA_ROOT,
                      segment_num=10, data_split="train",
                      behav_mode="orig_all_behave_velo",
                      normalize_behavior="zscore"):
    """
    Load behavioral variables from all training segments for all sessions.
    Returns dict: {variable: np.array [T_total]}
    Also returns the per-session normalization stats for clamping.
    """
    from dataloader import MouseDatasetSegNewBehav

    all_speed, all_pitch, all_roll = [], [], []
    all_phi, all_th, all_eyerad   = [], [], []

    for fid in file_ids:
        data_dir = (f"{data_root}/mouse-data-{segment_num}-segment-split-70-30-48ms"
                    f"/{fid}")
        for seg_i in range(segment_num):
            speed  = np.load(f"{data_dir}/{data_split}_speed_seg_{seg_i}.npy")
            pitch  = np.load(f"{data_dir}/{data_split}_pitch_seg_{seg_i}.npy")
            roll   = np.load(f"{data_dir}/{data_split}_roll_seg_{seg_i}.npy")
            phi    = np.load(f"{data_dir}/{data_split}_phi_seg_{seg_i}.npy")
            th     = np.load(f"{data_dir}/{data_split}_th_seg_{seg_i}.npy")
            eyerad = np.load(f"{data_dir}/{data_split}_eyerad_seg_{seg_i}.npy")

            all_speed.append(speed);   all_pitch.append(pitch)
            all_roll.append(roll);     all_phi.append(phi)
            all_th.append(th);         all_eyerad.append(eyerad)

    return {
        "speed":  np.concatenate(all_speed),
        "pitch":  np.concatenate(all_pitch),
        "roll":   np.concatenate(all_roll),
        "phi":    np.concatenate(all_phi),
        "th":     np.concatenate(all_th),
        "eyerad": np.concatenate(all_eyerad),
    }


def compute_behavioral_percentiles(behav_dict, pct_lo=10, pct_hi=90):
    """
    Compute low (pct_lo) and high (pct_hi) percentile thresholds
    for each behavioral variable.
    Returns dict: {variable: (lo_val, hi_val)}
    """
    thresholds = {}
    for key, arr in behav_dict.items():
        arr_clean = arr[np.isfinite(arr)]
        thresholds[key] = (
            float(np.percentile(arr_clean, pct_lo)),
            float(np.percentile(arr_clean, pct_hi)),
        )
    return thresholds


def plot_behavioral_distributions(behav_dict, thresholds=None,
                                   save_path=None):
    """
    Plot histograms of behavioral variables from training data.
    Optionally mark 10th/90th percentile thresholds.
    """
    var_labels = {
        "speed":  "Body speed (cm/s)",
        "pitch":  "Head pitch (rad)",
        "roll":   "Head roll (rad)",
        "phi":    "Vertical eye pos. (rad)",
        "th":     "Horizontal eye pos. (rad)",
        "eyerad": "Pupil radius (px)",
    }
    keys = list(var_labels.keys())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()

    for i, key in enumerate(keys):
        ax  = axes[i]
        arr = behav_dict[key]
        arr = arr[np.isfinite(arr)]

        ax.hist(arr, bins=80, color="#555", alpha=0.75, density=True)

        if thresholds and key in thresholds:
            lo, hi = thresholds[key]
            ax.axvline(lo, color="#2166ac", lw=1.5, ls="--",
                       label=f"{thresholds.get('_pct_lo', 10)}th pct: {lo:.3f}")
            ax.axvline(hi, color="#d73027", lw=1.5, ls="--",
                       label=f"{thresholds.get('_pct_hi', 90)}th pct: {hi:.3f}")
            ax.legend(fontsize=7)

        ax.set_xlabel(var_labels[key], fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.set_title(key, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Training data behavioral distributions (all sessions)",
                 fontsize=11, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved → {save_path}")
    plt.show()
    return fig


def define_behavioral_states(thresholds):
    """
    Define the four behavioral states for Fig 3 using 10/90th percentiles.
    Returns list of state dicts: {name, speed_range, pitch_range}
    """
    spd_lo, spd_hi  = thresholds["speed"]
    pit_lo, pit_hi  = thresholds["pitch"]

    states = [
        {
            "name":        "stationary_head_down",
            "speed_range": (0,      spd_lo),
            "pitch_range": (-np.inf, pit_lo),
            "description": "Low speed, low pitch (head down)",
        },
        {
            "name":        "stationary_head_up",
            "speed_range": (0,      spd_lo),
            "pitch_range": (pit_hi, np.inf),
            "description": "Low speed, high pitch (head up)",
        },
        {
            "name":        "locomoting_head_down",
            "speed_range": (spd_hi, np.inf),
            "pitch_range": (-np.inf, pit_lo),
            "description": "High speed, low pitch",
        },
        {
            "name":        "locomoting_head_up",
            "speed_range": (spd_hi, np.inf),
            "pitch_range": (pit_hi, np.inf),
            "description": "High speed, high pitch",
        },
    ]

    print("\nBehavioral states for clamped replay:")
    for s in states:
        print(f"  {s['name']}: speed ∈ {s['speed_range']}, "
              f"pitch ∈ {s['pitch_range']}")
    return states


def sample_behavioral_state(behav_dict, state, n_samples=100, seed=42):
    """
    Sample behavioral vectors matching a given state definition.
    Returns mean behavioral vector [behav_dim] for clamping.
    (Uses ACTUAL data samples, not synthetic values.)
    """
    rng = np.random.default_rng(seed)
    speed = behav_dict["speed"]
    pitch = behav_dict["pitch"]

    spd_lo, spd_hi = state["speed_range"]
    pit_lo, pit_hi = state["pitch_range"]

    mask = (
        (speed >= spd_lo) & (speed < spd_hi) &
        (pitch >= pit_lo) & (pitch < pit_hi) &
        np.isfinite(speed) & np.isfinite(pitch)
    )

    n_matching = mask.sum()
    if n_matching < 10:
        raise ValueError(f"Only {n_matching} frames match state '{state['name']}'")

    idx    = np.where(mask)[0]
    chosen = rng.choice(idx, size=min(n_samples, len(idx)), replace=False)

    # Build mean behavioral vector in order matching dataloader:
    # orig_all_behave_velo: [speed, pitch, roll, phi, th, eyerad,
    #                        pitch_diff, roll_diff, phi_diff, th_diff, eyerad_diff]
    keys_orig = ["speed", "pitch", "roll", "phi", "th", "eyerad"]
    keys_diff = ["pitch", "roll", "phi", "th", "eyerad"]

    vec = np.zeros(11)
    for i, k in enumerate(keys_orig):
        vec[i] = np.nanmean(behav_dict[k][chosen])
    for i, k in enumerate(keys_diff):
        arr  = behav_dict[k]
        diff = np.diff(arr, prepend=arr[0])
        vec[6 + i] = np.nanmean(diff[chosen])

    print(f"  Sampled {len(chosen)} frames for '{state['name']}'")
    print(f"  Mean speed={vec[0]:.3f}, pitch={vec[1]:.3f}")
    return vec


# ===========================================================
# PART B: Drifting grating generation and model replay
# ===========================================================

def generate_drifting_grating(T, H, W, orientation_deg, spatial_freq,
                               temporal_freq, dt, contrast, device,
                               blank_frames=0):
    """
    Generate a drifting sinusoidal grating, optionally with blank prepend.

    Returns: Tensor [blank_frames + T, 1, H, W], float32, range [0, 1]

    Parameters
    ----------
    T             : number of DRIFTING grating frames
    H, W          : image height and width (pixels)
    orientation_deg : grating orientation (degrees, 0=vertical bars moving right)
    spatial_freq  : cycles per image width
    temporal_freq : Hz (temporal frequency)
    dt            : seconds per frame (0.048)
    contrast      : Michelson contrast [0, 1]
    blank_frames  : number of mean-gray (0.5) frames prepended before grating
    """
    theta_rad = np.deg2rad(orientation_deg)
    sf_px     = spatial_freq / W  # cycles per pixel

    # Spatial grid
    ys = np.arange(H) - H / 2
    xs = np.arange(W) - W / 2
    xx, yy = np.meshgrid(xs, ys)

    # Grating direction (perpendicular to bars)
    spatial_phase = 2 * np.pi * sf_px * (
        xx * np.cos(theta_rad) + yy * np.sin(theta_rad)
    )  # [H, W]

    frames = []
    # Blank frames: mean gray (0.5)
    for _ in range(blank_frames):
        frames.append(np.full((H, W), 0.5, dtype=np.float32))

    # Drifting grating frames
    for t in range(T):
        temporal_phase = 2 * np.pi * temporal_freq * t * dt
        grating = contrast * np.sin(spatial_phase + temporal_phase)
        frame = 0.5 + 0.5 * grating
        frames.append(frame.astype(np.float32))

    video = np.stack(frames, axis=0)  # [blank + T, H, W]
    return torch.tensor(video[:, None], dtype=torch.float32, device=device)


def run_model_on_grating(model, video, behav_state_vec, file_id, seq_len,
                          device):
    """
    Run model on grating video with clamped behavioral state.
    Batches all sliding windows for efficiency.

    video:           Tensor [T, 1, H, W]
    behav_state_vec: np.array [behav_dim] — mean behavioral state

    Returns: pred [T - seq_len + 1, N_neurons]
    """
    model.eval()
    T_total  = video.shape[0]
    n_clips  = T_total - seq_len + 1

    # Build all sliding windows at once: [n_clips, seq_len, 1, H, W]
    clips = torch.stack([video[i:i+seq_len] for i in range(n_clips)])

    # Expand behavioral inputs to match batch
    behav_state_t = torch.tensor(
        behav_state_vec, dtype=torch.float32, device=device
    ).unsqueeze(0).unsqueeze(0).expand(n_clips, seq_len, -1).contiguous()

    behav_vis_t = torch.zeros(n_clips, seq_len, 4, dtype=torch.float32, device=device)

    with torch.no_grad():
        pred = model(clips, behav_vis_t, behav_state_t, [file_id] * n_clips)

    return pred.cpu().numpy()  # [n_clips, N]


def run_model_on_gratings_batched(model, videos, behav_state_vec, file_id,
                                   seq_len, device, batch_size=64):
    """
    Run model on MULTIPLE grating videos, returning mean response per video.
    Much faster than calling run_model_on_grating one at a time.

    videos: list of Tensor [T, 1, H, W]
    Returns: list of np.array [N_neurons] (mean response per video)
    """
    model.eval()
    n_videos = len(videos)
    T = videos[0].shape[0]
    n_clips = T - seq_len + 1

    # Pre-build behavioral inputs (shared across all videos)
    behav_state_t = torch.tensor(
        behav_state_vec, dtype=torch.float32, device=device
    ).unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1).contiguous()

    behav_vis_t = torch.zeros(batch_size, seq_len, 4, dtype=torch.float32, device=device)

    # For mean responses: average all clips from each video into one prediction
    # We batch across videos (each video contributes its temporal mean)
    all_means = []

    for start in range(0, n_videos, batch_size):
        end = min(start + batch_size, n_videos)
        batch_videos = videos[start:end]
        B = len(batch_videos)

        # For each video, take the middle clip (representative frame)
        # This is faster than averaging all clips and gives similar tuning
        mid = n_clips // 2
        clips = torch.stack([v[mid:mid+seq_len] for v in batch_videos])  # [B, seq_len, 1, H, W]

        with torch.no_grad():
            pred = model(
                clips,
                behav_vis_t[:B],
                behav_state_t[:B],
                [file_id] * B
            )  # [B, N]
        all_means.append(pred.cpu().numpy())

    return np.concatenate(all_means, axis=0)  # [n_videos, N]


def run_grating_replay(
    model, file_ids, behav_states, behav_vecs,
    seq_len=5, results_dir=RESULTS_DIR, device=None
):
    """
    Full grating replay across all orientations × spatial freqs × behavioral states.

    behav_states: list of state dicts (from define_behavioral_states)
    behav_vecs:   dict {state_name: np.array [behav_dim]}

    Saves results to {results_dir}/grating_responses.pkl

    Output structure:
    {
      file_id: {
        state_name: {
          (ori, sf): np.array [T_evoked, N_neurons]  (mean across grating frames)
        }
      }
    }
    """
    os.makedirs(results_dir, exist_ok=True)
    H, W = IMAGE_SIZE

    results = {}

    for file_id in file_ids:
        print(f"\nFile: {file_id}")
        results[file_id] = {}

        for state in behav_states:
            state_name = state["name"]
            behav_vec  = behav_vecs[state_name]
            print(f"  State: {state_name}")
            results[file_id][state_name] = {}

            # Cache generated gratings to avoid regeneration
            grating_cache = {}

            for ori in ORIENTATIONS:
                for sf in SPATIAL_FREQS:
                    key = (ori, sf)
                    if key not in grating_cache:
                        grating_cache[key] = generate_drifting_grating(
                            T=GRATING_FRAMES, H=H, W=W,
                            orientation_deg=ori, spatial_freq=sf,
                            temporal_freq=TEMPORAL_FREQ, dt=DT,
                            contrast=CONTRAST, device=device,
                        )

                    video = grating_cache[key]
                    pred  = run_model_on_grating(
                        model, video, behav_vec, file_id, seq_len, device
                    )
                    # Evoked response: mean over grating frames
                    results[file_id][state_name][key] = pred.mean(axis=0)  # [N]

            print(f"    Done {len(ORIENTATIONS) * len(SPATIAL_FREQS)} conditions")

    save_path = os.path.join(results_dir, "grating_responses.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved grating responses → {save_path}")
    return results


def compute_orientation_tuning(results, file_id, state_name, sf=4):
    """
    Extract orientation tuning curve for each neuron at a given spatial freq.
    Returns: ori_tuning [n_orientations, N_neurons]
    """
    n_ori  = len(ORIENTATIONS)
    key0   = (ORIENTATIONS[0], sf)
    N      = results[file_id][state_name][key0].shape[0]
    tuning = np.zeros((n_ori, N))

    for i, ori in enumerate(ORIENTATIONS):
        tuning[i] = results[file_id][state_name][(ori, sf)]

    return tuning


def plot_orientation_tuning_comparison(results, file_id, neuron_idx=0,
                                        sf=4, save_path=None):
    """
    Plot orientation tuning for a single neuron under each behavioral state.
    """
    state_names = list(results[file_id].keys())
    colors = ["#2166ac", "#92c5de", "#d73027", "#f4a582"]

    fig, ax = plt.subplots(1, 1, figsize=(5, 4), subplot_kw={"projection": "polar"})

    for state_name, color in zip(state_names, colors):
        tuning = compute_orientation_tuning(results, file_id, state_name, sf)
        r      = tuning[:, neuron_idx]
        theta  = np.deg2rad(ORIENTATIONS)
        # Close the circle
        theta  = np.append(theta, theta[0])
        r      = np.append(r, r[0])
        ax.plot(theta, r, color=color, lw=1.8, label=state_name.replace("_", " "))

    ax.set_title(f"{file_id} | neuron {neuron_idx} | SF={sf} c/deg", fontsize=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)
    plt.show()
    return fig


# ===========================================================
# Entry point
# ===========================================================

def load_model_for_replay(device=None, override_cfg=None, seed=None, weight_path=None):
    """Load the trained model for grating replay.

    Parameters
    ----------
    override_cfg : Config-like, optional
        Pass cfg_ns to load the NoShifter variant (SHIFTER=False, separate weights dir).
        Defaults to the standard cfg.
    seed : int, optional
        Load the checkpoint for this training seed. Seed 0 (or None) is the canonical model and
        uses the unsuffixed name; any other seed resolves to `..._seed{N}_val.pth`. Use this to
        replay a multi-seed set through the identical protocol.
    weight_path : str or Path, optional
        Load this checkpoint directly, ignoring `seed`. For checkpoints that do not follow the
        naming convention.
    """
    from training import get_num_neurons
    from models.FoundationFiLMLSTMCombiner_v5 import FoundationFiLMLSTMCombiner_v5

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _cfg = override_cfg if override_cfg is not None else cfg
    _file_ids = _cfg.FILE_IDS

    class Args:
        file_ids    = _file_ids
        num_neurons = {fid: get_num_neurons(fid) for fid in _file_ids}
        behav_mode  = _cfg.BEHAV_MODE
        behav_dim   = _cfg.BEHAV_DIM
        shifter     = _cfg.SHIFTER
        seq_len     = _cfg.SEQ_LEN
        hidden_size = _cfg.HIDDEN_SIZE
        lstm_hidden = _cfg.LSTM_HIDDEN

    weight_path = str(weight_path) if weight_path is not None else str(_cfg.best_val_path(seed=seed))
    print(f"Loading model: {weight_path}")

    model = FoundationFiLMLSTMCombiner_v5(Args).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    model.eval()
    print(f"  Loaded on {device}")
    return model, Args


def load_clamp_values(filename="clamp_values.pkl", states=None):
    """Load pre-computed behavioural clamp values.

    Parameters
    ----------
    filename : str
        Which clamp file to read from ``cfg.behav_dist_dir``. The default is the published
        13-state set. Figure 4 uses ``clamp_values_eqz15.pkl`` -- the equal-drive set, in which
        every behaviour is swept the same distance (1.500z from its own P10) so the six are
        compared on matched drive.
    states : list of str, optional
        Return only these states. Use it to replay a subset without touching the rest.
    """
    clamp_path = cfg.behav_dist_dir / filename
    if not clamp_path.exists():
        raise FileNotFoundError(
            f"{filename} not found at {clamp_path}\n"
            "See the README: the clamp values ship in the reproduction bundle under data/."
        )
    with open(clamp_path, "rb") as f:
        data = pickle.load(f)
    out = data["states"]
    if states is not None:
        missing = [s for s in states if s not in out]
        if missing:
            raise KeyError(f"{clamp_path.name} has no states {missing}")
        out = {s: out[s] for s in states}
    print(f"Loaded {len(out)} behavioral states from {clamp_path}")
    return out


def run_coarse_replay(model, model_args, states_dict, device,
                      grating_frames=30, blank_frames=0):
    """
    Lightweight coarse-grid replay for arbitrary behavioral states.
    Used by correlated_clamping_replay.py to validate PC1 sweep results.

    Visual grid: 12 orientations × 3 SFs × 1 contrast = 36 conditions.
    Returns dict: {state_name: {file_id: {(ori, sf, contrast): mean_resp [N]}}}
    Does NOT save to disk — caller handles persistence.
    """
    seq_len = model_args.seq_len
    H, W = IMAGE_SIZE
    total_frames = blank_frames + grating_frames
    n_clips = total_frames - seq_len + 1
    grating_clip_start = blank_frames

    coarse_oris     = list(range(0, 360, 30))   # 12
    coarse_sfs      = [3, 8, 20]                # low / mid / high
    coarse_contrast = [COARSE_CONTRAST]             # 0.714

    # Pre-generate stimuli (shared across all states)
    conditions = []
    videos = []
    for ori in coarse_oris:
        for sf in coarse_sfs:
            for c in coarse_contrast:
                vid = generate_drifting_grating(
                    T=grating_frames, H=H, W=W,
                    orientation_deg=ori, spatial_freq=sf,
                    temporal_freq=TEMPORAL_FREQ, dt=DT,
                    contrast=c, device=device,
                    blank_frames=blank_frames,
                )
                conditions.append((ori, sf, c))
                videos.append(vid)

    # Stack all clips once: [n_cond * n_clips, seq_len, 1, H, W]
    all_clips = torch.cat(
        [torch.stack([vid[i:i+seq_len] for i in range(n_clips)]) for vid in videos],
        dim=0
    )
    n_cond = len(conditions)
    print(f"  Coarse grid: {n_cond} conditions × {n_clips} clips = {n_cond*n_clips} forward passes")

    output = {}
    for state_name, behav_vec in states_dict.items():
        behav_t = torch.tensor(behav_vec, dtype=torch.float32, device=device)
        behav_t = behav_t.unsqueeze(0).unsqueeze(0).expand(n_cond * n_clips, seq_len, -1).contiguous()
        behav_v = torch.zeros(n_cond * n_clips, seq_len, 4, dtype=torch.float32, device=device)

        output[state_name] = {}
        for file_id in FILE_IDS:
            preds = []
            chunk = 256
            for s in range(0, n_cond * n_clips, chunk):
                e = min(s + chunk, n_cond * n_clips)
                with torch.no_grad():
                    p = model(all_clips[s:e], behav_v[s:e], behav_t[s:e],
                              [file_id] * (e - s))
                preds.append(p.cpu().numpy())
            preds = np.concatenate(preds, axis=0)   # [n_cond*n_clips, N]

            cond_results = {}
            for ci, key in enumerate(conditions):
                clip_preds = preds[ci*n_clips:(ci+1)*n_clips]
                cond_results[key] = clip_preds[grating_clip_start:].mean(axis=0)
            output[state_name][file_id] = cond_results

        print(f"    {state_name}: done", flush=True)

    return output


def run_visual_grid(model, model_args, states_dict, device,
                    results_dir=RESULTS_DIR, batch_size=8,
                    grating_frames=70, blank_frames=5):
    """
    MODE 1 — Fine visual grid x coarse behavior grid.
    Full orientation x SF x contrast sweep for each behavioral state.
    Saves BOTH mean and time-resolved responses.
    Batched for GPU efficiency.

    Stimulus: blank_frames of gray (0.5) + grating_frames of drifting grating.
    Output separates blank response (for F1/F0 baseline) from grating response.

    Used for: Fig 2 (tuning), Fig 3 (state modulation), F1/F0.
    """
    os.makedirs(results_dir, exist_ok=True)
    seq_len = model_args.seq_len
    H, W = IMAGE_SIZE
    total_frames = blank_frames + grating_frames

    # Pre-generate ALL grating videos (shared across states/mice)
    print(f"Pre-generating grating stimuli ({blank_frames} blank + {grating_frames} drifting)...")
    conditions = []
    videos = []
    for ori in ORIENTATIONS:
        for sf in SPATIAL_FREQS:
            for contrast in CONTRASTS:
                video = generate_drifting_grating(
                    T=grating_frames, H=H, W=W,
                    orientation_deg=ori, spatial_freq=sf,
                    temporal_freq=TEMPORAL_FREQ, dt=DT,
                    contrast=contrast, device=device,
                    blank_frames=blank_frames,
                )
                conditions.append((ori, sf, contrast))
                videos.append(video)
    n_cond = len(conditions)
    n_clips = total_frames - seq_len + 1
    # Number of clips that fall entirely within the grating period
    n_grating_clips = grating_frames - seq_len + 1
    # Index where grating clips start (first clip fully in grating period)
    grating_clip_start = blank_frames  # clips 0..blank_frames-1 overlap blank
    print(f"  {n_cond} conditions, {n_clips} total clips, "
          f"{n_grating_clips} grating-only clips (from clip {grating_clip_start})")

    for state_name, behav_vec in states_dict.items():
        print(f"\n{'='*60}")
        print(f"[visual_grid] State: {state_name}")
        print(f"  behav_vec z-scored: {np.round(behav_vec[:6], 3)}")

        # Build behavioral inputs once per state
        behav_state_1 = torch.tensor(
            behav_vec, dtype=torch.float32, device=device
        ).unsqueeze(0).unsqueeze(0).expand(1, seq_len, -1).contiguous()
        behav_vis_1 = torch.zeros(1, seq_len, 4, dtype=torch.float32, device=device)

        results_mean = {}
        results_time = {}

        for file_id in FILE_IDS:
            print(f"  Mouse: {file_id}", end="", flush=True)
            results_mean[file_id] = {}
            results_time[file_id] = {}

            # Process in batches of conditions
            for batch_start in range(0, n_cond, batch_size):
                batch_end = min(batch_start + batch_size, n_cond)
                B = batch_end - batch_start
                batch_keys = conditions[batch_start:batch_end]
                batch_vids = videos[batch_start:batch_end]

                # For time-resolved: run all clips per video
                # Stack all clips from all videos in this batch
                all_clips = []
                clip_counts = []
                for vid in batch_vids:
                    clips = torch.stack([vid[i:i+seq_len] for i in range(n_clips)])
                    all_clips.append(clips)
                    clip_counts.append(n_clips)

                # Concatenate: [B * n_clips, seq_len, 1, H, W]
                all_clips_t = torch.cat(all_clips, dim=0)
                total = all_clips_t.shape[0]

                # Expand behavioral inputs
                bs_expanded = behav_state_1.expand(total, -1, -1).contiguous()
                bv_expanded = behav_vis_1.expand(total, -1, -1).contiguous()

                # Run model in sub-batches to manage VRAM
                max_batch = min(256, batch_size * n_clips)
                preds = []
                for sub_start in range(0, total, max_batch):
                    sub_end = min(sub_start + max_batch, total)
                    with torch.no_grad():
                        pred = model(
                            all_clips_t[sub_start:sub_end],
                            bv_expanded[sub_start:sub_end],
                            bs_expanded[sub_start:sub_end],
                            [file_id] * (sub_end - sub_start)
                        )
                    preds.append(pred.cpu().numpy())

                all_preds = np.concatenate(preds, axis=0)  # [total, N]

                # Split back into per-condition results
                # Separate blank period from grating period
                offset = 0
                for i, key in enumerate(batch_keys):
                    nc = clip_counts[i]
                    pred_cond = all_preds[offset:offset+nc]  # [n_clips, N]
                    # Grating-only clips: skip clips that overlap blank period
                    grating_pred = pred_cond[grating_clip_start:]
                    results_mean[file_id][key] = grating_pred.mean(axis=0)
                    results_time[file_id][key] = pred_cond  # full trace (blank + grating)
                    offset += nc

                print(".", end="", flush=True)

            print(f" {n_cond} conditions done")

        # Save
        path_mean = os.path.join(results_dir, f"grating_mean_{state_name}{FNAME_SUFFIX}.pkl")
        with open(path_mean, "wb") as f:
            pickle.dump(results_mean, f)
        path_time = os.path.join(results_dir, f"grating_time_{state_name}{FNAME_SUFFIX}.pkl")
        with open(path_time, "wb") as f:
            pickle.dump(results_time, f)
        print(f"  Saved -> {path_mean}")
        print(f"  Saved -> {path_time}")


def run_behavior_grid(model, model_args, device,
                      results_dir=RESULTS_DIR, grating_frames=30, blank_frames=0):
    """
    MODE 2 — Dense behavior grid x coarse visual grid.
    Sweep each behavioral variable across 11 percentile steps while holding
    all others at z=0 (neutral). Speed held at 0 (stationary) for non-speed sweeps.

    Coarse visual: 12 orientations × 3 SFs × 1 contrast (max).
    Uses same blank+grating stimulus as run_visual_grid.

    Output: {behav_var: {z_value: {file_id: mean_response [N]}}}
    Mean response averaged across all visual conditions per behavioral state.
    """
    os.makedirs(results_dir, exist_ok=True)
    seq_len = model_args.seq_len
    H, W = IMAGE_SIZE
    total_frames = blank_frames + grating_frames

    # Load clamp data for percentile info
    clamp_path = cfg.behav_dist_dir / "clamp_values.pkl"
    with open(str(clamp_path), "rb") as f:
        clamp_data = pickle.load(f)
    zstats = clamp_data["zscore_stats"]
    behav_keys = clamp_data["behav_keys"][:cfg.BEHAV_DIM]

    # Coarse visual grid
    coarse_oris = list(range(0, 360, 30))     # 12 orientations
    coarse_sfs = [3, 8, 20]                    # low, mid, high (non-zero)
    coarse_contrast = [COARSE_CONTRAST]            # 0.714 contrast — moderate, not saturating

    # Dense behavior: 11 z-score steps from ~P5 to ~P95
    z_steps = np.array([-2.0, -1.5, -1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0, 1.5, 2.0])

    n_visual = len(coarse_oris) * len(coarse_sfs) * len(coarse_contrast)
    print(f"\n[behavior_grid] Coarse visual: {n_visual} conditions")
    print(f"  Dense behavior: {len(z_steps)} z-steps per variable")
    print(f"  Variables: {behav_keys}")
    print(f"  Stimulus: {blank_frames} blank + {grating_frames} drifting frames")

    # Pre-generate coarse visual stimuli
    coarse_videos = []
    for ori in coarse_oris:
        for sf in coarse_sfs:
            for c in coarse_contrast:
                video = generate_drifting_grating(
                    T=grating_frames, H=H, W=W,
                    orientation_deg=ori, spatial_freq=sf,
                    temporal_freq=TEMPORAL_FREQ, dt=DT,
                    contrast=c, device=device,
                    blank_frames=blank_frames,
                )
                coarse_videos.append(video)

    n_clips = total_frames - seq_len + 1
    grating_clip_start = blank_frames

    # Speed stationary z-score (for non-speed sweeps)
    speed_stat_z = (0.0 - zstats["speed"]["mean"]) / (zstats["speed"]["std"] + 1e-8)

    results = {}  # {behav_var: {z_val: {file_id: mean_response [N]}}}

    for bvar in behav_keys:
        print(f"\n  Sweeping: {bvar}")
        results[bvar] = {}

        for z_val in z_steps:
            # Build behavioral vector: z=0 for all, except swept variable
            vec = np.zeros(cfg.BEHAV_DIM)
            # Set speed to stationary for non-speed sweeps
            speed_idx = behav_keys.index("speed")
            if bvar != "speed":
                vec[speed_idx] = speed_stat_z
            # Set the swept variable
            bvar_idx = behav_keys.index(bvar)
            vec[bvar_idx] = z_val

            # Build behavioral inputs
            behav_state_t = torch.tensor(
                vec, dtype=torch.float32, device=device
            ).unsqueeze(0).unsqueeze(0).expand(1, seq_len, -1).contiguous()
            behav_vis_t = torch.zeros(1, seq_len, 4, dtype=torch.float32, device=device)

            results[bvar][float(z_val)] = {}

            for file_id in FILE_IDS:
                # Run all coarse visual conditions
                all_mean_resp = []
                for video in coarse_videos:
                    # Sliding window
                    clips = torch.stack([video[i:i+seq_len] for i in range(n_clips)])
                    bs_exp = behav_state_t.expand(n_clips, -1, -1).contiguous()
                    bv_exp = behav_vis_t.expand(n_clips, -1, -1).contiguous()

                    # Sub-batch to manage VRAM
                    preds = []
                    for s in range(0, n_clips, 256):
                        e = min(s + 256, n_clips)
                        with torch.no_grad():
                            pred = model(clips[s:e], bv_exp[s:e], bs_exp[s:e],
                                        [file_id] * (e - s))
                        preds.append(pred.cpu().numpy())
                    all_preds = np.concatenate(preds, axis=0)
                    # Use grating-only clips for mean
                    grating_mean = all_preds[grating_clip_start:].mean(axis=0)
                    all_mean_resp.append(grating_mean)

                # Average across all visual conditions
                results[bvar][float(z_val)][file_id] = np.mean(all_mean_resp, axis=0)

            print(".", end="", flush=True)
        print(f" done ({len(z_steps)} steps)")

    save_path = os.path.join(results_dir, "behavior_grid_results.pkl")
    with open(save_path, "wb") as f:
        pickle.dump({"results": results, "z_steps": z_steps.tolist(),
                     "behav_keys": behav_keys,
                     "coarse_visual": {"oris": coarse_oris, "sfs": coarse_sfs,
                                       "contrast": coarse_contrast}}, f)
    print(f"\nSaved -> {save_path}")
    return results


def run_behavior_visual_grid(model, model_args, device,
                             results_dir=RESULTS_DIR, grating_frames=30, blank_frames=0):
    """
    MODE 3 — Dense behavior grid × coarse visual grid, saving per-condition responses.

    Identical sweep to run_behavior_grid (same coarse visual grid and z-steps), but instead
    of averaging across visual conditions, saves a per-(ori, sf, contrast) response dict for
    each behavior × z-step combination.  This enables affine trajectory analysis:

        R(z) = a(z) + b(z) × R(z=0)   per neuron, fitted across the 36 visual conditions.

    Output files (66 total):
        behavior_visual_{bvar}_z{z_val:+.2f}.pkl
        Format: {file_id: {(float(ori), float(sf), float(contrast)): array[N_fid]}}
        — same format as grating_mean_{state}.pkl, compatible with _load_visual_response().

    Coarse visual: 12 ori × 3 SF × 1 contrast = 36 conditions (enough for stable 2-param OLS).
    """
    os.makedirs(results_dir, exist_ok=True)
    seq_len = model_args.seq_len
    H, W = IMAGE_SIZE
    total_frames = blank_frames + grating_frames

    # Load clamp data
    clamp_path = cfg.behav_dist_dir / "clamp_values.pkl"
    with open(str(clamp_path), "rb") as f:
        clamp_data = pickle.load(f)
    zstats     = clamp_data["zscore_stats"]
    behav_keys = clamp_data["behav_keys"][:cfg.BEHAV_DIM]

    # Coarse visual grid — same as run_behavior_grid
    coarse_oris     = list(range(0, 360, 30))   # 12 orientations
    coarse_sfs      = [3, 8, 20]                # low, mid, high (non-zero)
    coarse_contrast = [COARSE_CONTRAST]            # 0.714 contrast

    # Condition list (keeps (ori, sf, c) aligned with coarse_videos)
    coarse_conditions = [(ori, sf, c)
                         for ori in coarse_oris
                         for sf  in coarse_sfs
                         for c   in coarse_contrast]
    n_visual = len(coarse_conditions)

    # Dense behavior: 11 z-score steps (same as run_behavior_grid)
    z_steps = np.array([-2.0, -1.5, -1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0, 1.5, 2.0])

    print(f"\n[behavior_visual_grid] Coarse visual: {n_visual} conditions (per-condition saving)")
    print(f"  Dense behavior: {len(z_steps)} z-steps per variable")
    print(f"  Variables: {behav_keys}")
    print(f"  Output: {n_visual * len(z_steps) * len(behav_keys)} condition×neuron matrices "
          f"across {len(z_steps) * len(behav_keys)} pkl files")

    # Pre-generate coarse visual stimuli (aligned with coarse_conditions)
    coarse_videos = []
    for ori, sf, c in coarse_conditions:
        video = generate_drifting_grating(
            T=grating_frames, H=H, W=W,
            orientation_deg=ori, spatial_freq=sf,
            temporal_freq=TEMPORAL_FREQ, dt=DT,
            contrast=c, device=device,
            blank_frames=blank_frames,
        )
        coarse_videos.append(video)

    n_clips = total_frames - seq_len + 1
    grating_clip_start = blank_frames

    # Speed stationary z-score
    speed_stat_z = (0.0 - zstats["speed"]["mean"]) / (zstats["speed"]["std"] + 1e-8)

    for bvar in behav_keys:
        print(f"\n  Sweeping: {bvar}")
        speed_idx = behav_keys.index("speed")
        bvar_idx  = behav_keys.index(bvar)

        for z_val in z_steps:
            # Build behavioral vector
            vec = np.zeros(cfg.BEHAV_DIM)
            if bvar != "speed":
                vec[speed_idx] = speed_stat_z
            vec[bvar_idx] = z_val

            behav_state_t = torch.tensor(
                vec, dtype=torch.float32, device=device
            ).unsqueeze(0).unsqueeze(0).expand(1, seq_len, -1).contiguous()
            behav_vis_t = torch.zeros(1, seq_len, 4, dtype=torch.float32, device=device)

            # {fid: {(ori, sf, c): array[N_fid]}}
            per_fid_dict = {fid: {} for fid in FILE_IDS}

            for file_id in FILE_IDS:
                for video, (ori, sf, c) in zip(coarse_videos, coarse_conditions):
                    clips  = torch.stack([video[i:i+seq_len] for i in range(n_clips)])
                    bs_exp = behav_state_t.expand(n_clips, -1, -1).contiguous()
                    bv_exp = behav_vis_t.expand(n_clips, -1, -1).contiguous()

                    preds = []
                    for s in range(0, n_clips, 256):
                        e = min(s + 256, n_clips)
                        with torch.no_grad():
                            pred = model(clips[s:e], bv_exp[s:e], bs_exp[s:e],
                                         [file_id] * (e - s))
                        preds.append(pred.cpu().numpy())
                    all_preds = np.concatenate(preds, axis=0)
                    grating_mean = all_preds[grating_clip_start:].mean(axis=0)  # [N_fid]

                    per_fid_dict[file_id][(float(ori), float(sf), float(c))] = grating_mean

            fname = f"behavior_visual_{bvar}_z{z_val:+.2f}.pkl"
            save_path = os.path.join(results_dir, fname)
            with open(save_path, "wb") as f:
                pickle.dump(per_fid_dict, f)

            print(".", end="", flush=True)
        print(f" done ({len(z_steps)} steps)")

    print(f"\n[behavior_visual_grid] All files saved to {results_dir}")


if __name__ == "__main__":
    import argparse, sys
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, _root)
    sys.path.insert(0, os.path.join(_root, "src"))

    p = argparse.ArgumentParser(description="Drifting grating replay")
    p.add_argument("--mode", choices=["visual", "behavior", "both",
                                      "behavior_visual_grid"],
                   default="visual",
                   help="visual: fine visual grid x coarse behavior (Fig 2/3). "
                        "behavior: dense behavior grid x coarse visual (M4.4). "
                        "both: run both sequentially. "
                        "behavior_visual_grid: dense behavior x coarse visual, "
                        "saving per-condition dicts for affine trajectory analysis.")
    p.add_argument("--state", type=str, default=None,
                   help="For visual mode: specific state (e.g., stationary). "
                        "Omit to run all states from clamp_values.pkl.")
    p.add_argument("--logcontrast", action="store_true",
                   help="Replace the linear 0..1 contrast grid with 12 levels log-spaced over "
                        "1-100%% (plus 0) and use 24 directions, for the Atallah 2012 CRF fit. Output "
                        "files get a '_logC' suffix, so existing grating_*_<state>.pkl are NOT "
                        "overwritten. Use to test whether our high contrast exponents are an "
                        "artifact of under-sampling low contrast.")
    p.add_argument("--noshifter", action="store_true",
                   help="Run grating replay on BehavioralTwinV1NoShifter (SHIFTER=False). "
                        "Outputs to results/BehavioralTwinV1NoShifter/grating_replay/. "
                        "Original BehavioralTwinV1 results are untouched.")
    args = p.parse_args()

    if args.logcontrast:
        CONTRASTS = CONTRASTS_LOG
        ORIENTATIONS = ORIENTATIONS_LOGC
        FNAME_SUFFIX = "_logC"
        print(f"[logcontrast] contrast grid -> {CONTRASTS}")
        print(f"[logcontrast] orientations  -> {len(ORIENTATIONS)} ({ORIENTATIONS[1]-ORIENTATIONS[0]} deg steps)")
        print(f"[logcontrast] output suffix -> '{FNAME_SUFFIX}' (existing files untouched)")

    # Select active config — NoShifter uses separate weights_dir and grating_dir
    _active_cfg = _cfg_ns if args.noshifter else cfg
    _results_dir = str(_active_cfg.grating_dir)
    if args.noshifter:
        print(f"[NoShifter mode] Architecture: {_active_cfg.ARCHITECTURE_NAME}")
        print(f"[NoShifter mode] Output dir:   {_results_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_args = load_model_for_replay(device, override_cfg=_active_cfg)

    if args.mode in ("visual", "both"):
        all_states = load_clamp_values()
        if args.state:
            if args.state not in all_states:
                print(f"Unknown: '{args.state}'. Available: {list(all_states.keys())}")
                sys.exit(1)
            run_states = {args.state: all_states[args.state]}
        else:
            run_states = all_states
        run_visual_grid(model, model_args, run_states, device,
                        results_dir=_results_dir)

    if args.mode in ("behavior", "both"):
        # Load zscore stats for behavior grid
        clamp_path = cfg.behav_dist_dir / "clamp_values.pkl"
        with open(clamp_path, "rb") as f:
            clamp_data = pickle.load(f)
        behav_keys = clamp_data["behav_keys"]
        zscore_stats = clamp_data["zscore_stats"]
        run_behavior_grid(model, model_args, behav_keys, zscore_stats, device,
                          results_dir=_results_dir)

    if args.mode == "behavior_visual_grid":
        run_behavior_visual_grid(model, model_args, device,
                                 results_dir=_results_dir)

    print("\nGrating replay complete.")
