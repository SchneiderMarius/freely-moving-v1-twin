"""
config_no_shifter.py
====================
Config variant for BehavioralTwinV1NoShifter:
  - No shifter module (SHIFTER = False)
  - Input = VAE-inpainted, gaze-corrected images (VID_TYPE = "vid_mean_shifted_ae")
  - Separate ARCHITECTURE_NAME → separate results / figure / weight directories

Usage
-----
    from src.config_no_shifter import cfg_ns
"""

from config import Config, MACHINE_CONFIGS, _detect_machine
from pathlib import Path


class ConfigNoShifter(Config):
    """Identical to Config except: no shifter, shifted+inpainted input images."""

    ARCHITECTURE_NAME = "BehavioralTwinV1NoShifter"
    SHIFTER           = False
    VID_TYPE          = "vid_mean_shifted_ae"

    def __init__(self):
        super().__init__()
        # Override arch-specific derived paths with new architecture name
        arch = self.ARCHITECTURE_NAME
        self.arch_dir       = self.results_dir / arch
        self.grating_dir    = self.arch_dir / "grating_replay"
        self.tuning_dir     = self.arch_dir / "tuning_stationary"
        self.modulation_dir = self.arch_dir / "behavioral_modulation"
        self.rsa_dir        = self.arch_dir / "allen_rsa"
        self.mei_dir        = self.arch_dir / "mei"
        self.training_dir   = self.arch_dir / "training"
        self.gen_dir        = self.arch_dir / "generalization"
        self.fig_dir        = Path("figures") / arch
        # Weights go into a separate subfolder so nothing is overwritten
        self.weights_dir    = self.weights_dir / "no_shifter"


# Singleton — import this where needed
cfg_ns = ConfigNoShifter()
