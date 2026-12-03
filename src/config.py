"""
config.py
=========
Central configuration for the freely-moving V1 digital twin project.
Detects which machine is running and sets all paths accordingly.

Usage in any script:
    from config import cfg

    data = np.load(cfg.segment_dir("070921_J553RT") / "train_nsp_seg_0.npy")
    model.load_state_dict(torch.load(cfg.weights_dir / "model_val.pth"))

Adding a new machine:
    1. Find your hostname: python -c "import socket; print(socket.gethostname())"
    2. Add an entry to MACHINE_CONFIGS below following the same pattern.
    3. Set GDRIVE_RAW to where Google Drive syncs the raw H5 files on your machine.
"""

import os
import socket
import platform
from pathlib import Path

# Repo root = the directory containing this file's parent (config.py lives in src/).
# Used so "repo-relative" paths anchor to the repo, not the current working directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent

# ============================================================
# Machine configurations
# Add your machine hostname and paths here
# ============================================================

# Paths used when the hostname is not listed below. Everything is repo-relative, so the code
# imports and runs anywhere; point it at your data with the V1TWIN_* environment variables in
# ENV_OVERRIDES, or add an entry for your own hostname to MACHINE_CONFIGS.
DEFAULT_CONFIG = {
    "gdrive_raw":  _REPO_ROOT / "data" / "raw",
    "data_root":   _REPO_ROOT / "data" / "Niell_dataset",
    "weights_dir": _REPO_ROOT / "data" / "weights_behave",
    "results_dir": _REPO_ROOT / "data" / "results",
    "has_gpu":     False,
}

# Per-machine overrides, keyed by lower-cased hostname. Empty by default: the machine configs
# used for the published analyses were specific to our hardware and are not meaningful here.
MACHINE_CONFIGS = {}

# Fallback: override any path via environment variables
# export V1TWIN_DATA_ROOT=/my/path  →  overrides data_root
ENV_OVERRIDES = {
    "gdrive_raw":  "V1TWIN_GDRIVE_RAW",
    "data_root":   "V1TWIN_DATA_ROOT",
    "weights_dir": "V1TWIN_WEIGHTS_DIR",
    "results_dir": "V1TWIN_RESULTS_DIR",
}


# ============================================================
# Auto-detection logic
# ============================================================

def _detect_machine():
    """
    Detect which machine config to use.
    Priority:
      1. V1TWIN_MACHINE env var (explicit override)
      2. Hostname matching
      3. OS-based fallback
    """
    # Explicit override
    env_machine = os.environ.get("V1TWIN_MACHINE")
    if env_machine and env_machine in MACHINE_CONFIGS:
        return env_machine

    # Strip any domain suffix (e.g. "Mariuss-MacBook-Pro.local" -> "mariuss-macbook-pro")
    hostname = socket.gethostname().split(".")[0].lower()

    # Exact hostname match against known machines (most reliable)
    if hostname in MACHINE_CONFIGS:
        return hostname

    # OS-based fallbacks for hosts not explicitly listed
    if platform.system() == "Windows":
        return "marius"        # any Windows host -> Windows desktop config
    if platform.system() == "Linux":
        return "marius-g479"   # any Linux host -> Ubuntu GPU config
    if platform.system() == "Darwin":
        return "mariuss-macbook-pro"   # any macOS host -> Mac config; add another
                                       # Mac to MACHINE_CONFIGS keyed on its hostname
                                       # if you ever get a second one

    # Truly unknown machine: fail loudly with an actionable message rather than
    # defaulting to paths that don't exist on this host.
    raise RuntimeError(
        f"[config] Unrecognized machine (hostname '{hostname}', "
        f"OS '{platform.system()}'). Add an entry to MACHINE_CONFIGS in "
        f"src/config.py, or set V1TWIN_MACHINE to one of: "
        f"{', '.join(MACHINE_CONFIGS)}."
    )


class Config:
    """
    Project-wide configuration object.
    Access as cfg.data_root, cfg.weights_dir, etc.
    All paths are pathlib.Path objects.
    """

    # Architecture name — used in all results/figures path construction
    ARCHITECTURE_NAME = "BehavioralTwinV1"

    # Session IDs used throughout the project
    FILE_IDS = ["070921_J553RT", "110421_J569LT", "101521_J559NC"]

    # Preprocessing parameters
    CHUNK        = 3          # 3 × 16ms = 48ms
    TRAIN_RATIO  = 0.7
    SEGMENT_NUMS = [10]       # add 3,5,8 for sample-efficiency experiment

    # Model hyperparameters
    SEQ_LEN      = 5
    HIDDEN_SIZE  = 512
    LSTM_HIDDEN  = 512
    BEHAV_MODE   = "orig_all_behave"      # 6-dim: speed, pitch, roll, phi, th, eyerad
    BEHAV_DIM    = 6                       # [FLAG] try 11 if corr < 0.6
    SHIFTER      = True
    BATCH_SIZE   = 256
    LR           = 0.0004
    EPOCHS       = 100
    LAM_L1       = 1
    NORMALIZE    = "zscore"
    VID_TYPE     = "vid_mean"

    # Grating replay parameters
    import numpy as np
    ORIENTATIONS   = list(range(0, 360, 5))                            # 72 orientations
    SPATIAL_FREQS  = [0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32]       # 12 values incl SF=0
    TEMPORAL_FREQ  = 2                                                  # Hz [FLAG: may change to 1]
    CONTRASTS      = [round(i/7, 3) for i in range(8)]                 # 8 levels 0..1
    GRATING_FRAMES = 35
    DT             = 0.048
    IMAGE_SIZE     = (60, 80)
    DEG_PER_PX     = 120.0 / 80.0

    # Analysis parameters
    # Neuron inclusion. Switched from the smoothed to the RAW correlation on 2026-08-11:
    # the smoothed criterion kept 222/223 neurons and was effectively inert, and the paper
    # reports raw accuracy throughout. Raw >= 0.15 keeps 212/223. Deliberately permissive —
    # raw accuracy is higher for NW than BW cells (0.343 vs 0.293), so a stricter cut enriches
    # NW and would bias the very cell-type comparison Figure 2 makes.
    NEURON_INCLUSION_R_RAW    = 0.15       # min RAW Pearson r for neuron inclusion (canonical)
    NEURON_INCLUSION_R_SMOOTH = 0.15       # legacy smoothed criterion, retained for provenance
                                           #   (smoothed, k=41 kernel; ALL_RESULTS.md §1)
                                           #   applied via src.plot_utils.load_neuron_mask()
    LP_THRESHOLD              = 0.65       # bandpass criterion; canonical, applied uniformly
                                           #   (lp_ratio = SF0/SF_best; bandpass = lp_ratio < LP_THRESHOLD)

    # Tuning-metric methods are CANONICALIZED IN CODE, not configurable here.
    # The choices below are locked in pipeline/compute_tuning.py + src/analysis_tuning.py;
    # see archive/exploratory/figure_4/METRIC_IMPLEMENTATIONS.md for the full audit.
    #   OSI          : osi_po = (R_pref - R_orth)/(R_pref + R_orth)   (Niell & Stryker 2008 style)
    #   DSI          : dsi_pn = (R_pref - R_null)/(R_pref + R_null)   (preferred/null)
    #   SF tuning    : Difference-of-Gaussians fit                    (Niell & Stryker 2008)
    #   SF bandwidth : sf_bw_allori = DoG on all-orientation-averaged SF curve (§11)
    #   CRF          : Naka-Rushton at pref ori+SF, include c=0
    #   F1/F0        : f1f0_max = cosine-fit, max over ori×nz-SF      (Carandini & Ferster 2000)
    #   neuron filter: cfg.NEURON_INCLUSION_R_SMOOTH (above)
    #   bandpass     : cfg.LP_THRESHOLD (above)
    # (The former TUNING_METHOD_*/TOP_K_CONTRASTS/*_R2_MIN = None placeholders were
    #  removed 2026-05-27 — they were never read by any metric.)

    def __init__(self):
        machine = _detect_machine()
        # An unlisted hostname is the normal case for anyone else, so fall back to the
        # repo-relative defaults rather than failing.
        base    = MACHINE_CONFIGS.get(machine, DEFAULT_CONFIG).copy()

        # Apply env var overrides
        for key, env_var in ENV_OVERRIDES.items():
            val = os.environ.get(env_var)
            if val:
                base[key] = Path(val)

        self.machine     = machine
        self.gdrive_raw  = Path(base["gdrive_raw"])
        self.data_root   = Path(base["data_root"])
        self.weights_dir = Path(base["weights_dir"])
        self.results_dir = Path(base["results_dir"])
        self.has_gpu     = base["has_gpu"]

        # Derived paths — architecture-specific results
        arch = self.ARCHITECTURE_NAME
        self.unit_info_dir = self.data_root / "unit_info"
        self.arch_dir      = self.results_dir / arch
        self.grating_dir   = self.arch_dir / "grating_replay"
        self.tuning_dir    = self.arch_dir / "tuning_stationary"
        self.modulation_dir = self.arch_dir / "behavioral_modulation"
        self.rsa_dir       = self.arch_dir / "allen_rsa"
        self.mei_dir       = self.arch_dir / "mei"
        self.training_dir  = self.arch_dir / "training"
        self.gen_dir       = self.arch_dir / "generalization"
        # General (not architecture-specific)
        self.allen_dir     = self.results_dir / "general" / "allen_data"
        self.behav_dist_dir = self.results_dir / "general" / "behavioral_distributions"
        # Figures
        self.fig_dir       = Path("figures") / arch

    def segment_dir(self, file_id, segment_num=10):
        """Path to preprocessed segments for one session."""
        return (self.data_root /
                f"mouse-data-{segment_num}-segment-split-70-30-48ms" /
                file_id)

    def raw_h5_new(self, file_id):
        """Path to dt016 (16ms) H5 file for one session."""
        date = file_id.split("_")[0]
        return self.gdrive_raw / date / f"ModelData_{file_id}_dt016_rawWorldCam_2ds.h5"

    def raw_h5_old(self, file_id):
        """Path to dt025 H5 file (bad_units + waveforms) for one session."""
        date = file_id.split("_")[0]
        return self.gdrive_raw / date / f"{file_id}_ModelData_dt025_rawWorldCam_2ds.h5"

    @staticmethod
    def weight_basename(model_name, lam, dim, norm, seed=None):
        """Weight file basename, following the benchmark naming convention.

        `seed` is appended as `_seed{N}` for every seed EXCEPT 0. Seed 0 is the canonical model
        and keeps the original, unsuffixed name, so the released checkpoint and every reference
        to it stay valid. Multi-seed runs can therefore share one weights directory without
        overwriting each other or the canonical model.
        """
        stem = f"{model_name}_l1_{lam}_behave_dim_{dim}_norm_{norm[0]}{norm}"
        if seed not in (None, 0):
            stem += f"_seed{seed}"
        return stem

    def weight_stem(self, model_name, lam_l1=None, behav_dim=None, norm=None, seed=None):
        """Canonical weight file stem following benchmark naming convention."""
        lam  = lam_l1   if lam_l1   is not None else self.LAM_L1
        dim  = behav_dim if behav_dim is not None else self.BEHAV_DIM
        n    = norm      if norm      is not None else self.NORMALIZE
        return self.weights_dir / self.weight_basename(model_name, lam, dim, n, seed)

    def best_val_path(self, model_name="FoundationFiLMLSTMCombiner_v5",
                      **kwargs):
        return Path(str(self.weight_stem(model_name, **kwargs)) + "_val.pth")

    def best_train_path(self, model_name="FoundationFiLMLSTMCombiner_v5",
                        **kwargs):
        return Path(str(self.weight_stem(model_name, **kwargs)) + "_train.pth")

    def summary_path(self, model_name="FoundationFiLMLSTMCombiner_v5",
                     **kwargs):
        return Path(str(self.weight_stem(model_name, **kwargs)) + "_summary.pkl")

    def make_dirs(self):
        """Create all output directories."""
        for d in [self.weights_dir, self.results_dir, self.unit_info_dir,
                  self.allen_dir, self.mei_dir, self.grating_dir,
                  self.rsa_dir, self.tuning_dir, self.modulation_dir,
                  self.training_dir, self.gen_dir, self.behav_dist_dir,
                  self.fig_dir]:
            d.mkdir(parents=True, exist_ok=True)
        print(f"[config] Directories ready on {self.machine}")

    def print_summary(self):
        print(f"\n{'='*50}")
        print(f"Machine:     {self.machine}  (GPU: {self.has_gpu})")
        print(f"Drive raw:   {self.gdrive_raw}")
        print(f"Data root:   {self.data_root}")
        print(f"Weights:     {self.weights_dir}")
        print(f"Results:     {self.results_dir}")
        print(f"{'='*50}")
        # Check raw-data availability. On a figure-only machine (no GPU) the raw
        # H5s are intentionally absent — figures read results/, not raw data — so
        # report that as expected rather than alarming.
        any_raw = any(self.raw_h5_new(fid).exists() for fid in self.FILE_IDS)
        if not any_raw and not self.has_gpu:
            print("  raw data: not present (expected on a figure/writing machine)")
        else:
            for fid in self.FILE_IDS:
                h5 = self.raw_h5_new(fid)
                status = "OK" if h5.exists() else "MISSING"
                print(f"  {fid}: {status}  ({h5})")
        print()


# Singleton — import this everywhere
cfg = Config()


if __name__ == "__main__":
    cfg.print_summary()
    cfg.make_dirs()
