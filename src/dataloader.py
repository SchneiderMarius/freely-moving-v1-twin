"""
MouseDatasetSegNewBehav - Recovered from chat history
Dataset for freely moving mouse neural recordings.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset
from config import cfg


def normalize_movie(images):
    """Normalize images to [0, 1]."""
    mn, mx = images.min(), images.max()
    return (images - mn) / (mx - mn + 1e-8)


def normalize_movie_neg_pos_1(images):
    """Normalize images to [-1, +1]."""
    mn, mx = images.min(), images.max()
    return 2.0 * (images - mn) / (mx - mn + 1e-8) - 1.0


class MouseDatasetSegNewBehav(Dataset):
    """
    Constructs the mouse dataset (already split into train/test) for a given experiment.
    Works with data in: /hdd/aiwenxu/mouse-data-3-segment-split-70-30-48ms

    Parameters
    ----------
    file_id : str
        One of: "070921_J553RT", "110421_J569LT", "101521_J559NC"
    seg_idx : int
        Segment index: 0, 1, ..., segment_num - 1
    segment_num : int
        Can be 3, 5, 8 or 10 (default 10)
    data_split : str
        "train" or "test" (default "train")
    vid_type : str
        "vid_mean", "vid_middle" (head cam) or "vid_shift_mean", "vid_shift_middle" (eye shifted)
    seq_len : int
        Timesteps of images/behavior per sample (default 1)
    predict_offset : int
        Index offset (in timesteps) of neural activity vs end of image/behav window (default 1)
        Combined with seq_len:
          images/behav: [start_idx, ..., start_idx + seq_len - 1]
          neural spikes: [start_idx + seq_len - 1 + predict_offset]
    behav_mode : str
        "orig"                  -> speed, eyerad (2 dims, state only)
        "orig_velo"             -> speed, eyerad, eyerad_diff (3 dims)
        "orig_all_behave"       -> speed, pitch, roll, phi, th, eyerad (6 dims)
        "orig_all_behave_velo"  -> all 6 + diffs of pitch,roll,phi,th,eyerad (11 dims)
    norm_mode : str
        "01" -> normalize images to [0,1]
        "-1+1" -> normalize images to [-1,+1]
    normalize_behavior : str or bool
        "minmax" or "zscore" normalization using pre-computed stats from behavior_stats.npz
    """

    BEHAV_MODE_DIM = {
        "orig": 2,
        "orig_velo": 3,
        "orig_all_behave": 6,
        "orig_all_behave_velo": 11,
    }

    def __init__(
        self,
        file_id,
        seg_idx,
        segment_num=10,
        data_split="train",
        vid_type="vid_shift_mean",
        seq_len=1,
        predict_offset=1,
        behav_mode="orig",
        norm_mode="01",
        normalize_behavior="minmax",
    ):
        self.file_id = file_id
        self.seq_len = seq_len
        self.predict_offset = predict_offset

        if behav_mode not in self.BEHAV_MODE_DIM:
            raise ValueError(
                f"behav_mode must be one of {list(self.BEHAV_MODE_DIM.keys())}, got '{behav_mode}'"
            )
        self.behav_mode = behav_mode

        data_dir = str(cfg.segment_dir(file_id, segment_num))

        # --- Neural spikes ---
        all_nsp = np.load(f"{data_dir}/{data_split}_nsp_seg_{seg_idx}.npy")
        good_nsp = [all_nsp[:, i] for i in range(all_nsp.shape[1])]
        self.nsp = np.transpose(np.array(good_nsp))

        # --- Images ---
        self.images = np.load(f"{data_dir}/{data_split}_{vid_type}_seg_{seg_idx}.npy")
        if norm_mode == "01":
            self.images = normalize_movie(self.images)
        elif norm_mode == "-1+1":
            self.images = normalize_movie_neg_pos_1(self.images)
        else:
            raise ValueError("norm_mode must be '01' or '-1+1'")
        self.images = np.expand_dims(self.images, axis=1)  # [T, 1, H, W]

        # --- Behavioral variables ---
        behav_key_list = ["speed", "pitch", "roll", "phi", "th", "eyerad"]
        behavior_var_list = [
            np.load(f"{data_dir}/{data_split}_{k}_seg_{seg_idx}.npy")
            for k in behav_key_list
        ]
        behavior_var = np.stack(behavior_var_list, axis=1)
        behavior_var = np.nan_to_num(behavior_var)

        # Vision/pose indices: theta(4), phi(3), pitch(1), roll(2)
        ind_vision = [4, 3, 1, 2]
        ind_state = [0, 5]  # speed, eyerad
        self.behavior_vision = behavior_var[:, ind_vision]

        # Velocity (first derivative) variables
        behav_diff_key_list = ["pitch", "roll", "phi", "th", "eyerad"]
        behavior_var_diff_list = [
            np.diff(
                np.nan_to_num(np.load(f"{data_dir}/{data_split}_{k}_seg_{seg_idx}.npy")),
                prepend=0,
            )
            for k in behav_diff_key_list
        ]
        behavior_var_diff = np.stack(behavior_var_diff_list, axis=1)

        # --- Normalize behavioral state ---
        stats_path = os.path.join(data_dir, "behavior_stats.npz")

        if normalize_behavior and self.behav_mode == "orig":
            self.behavior_state = behavior_var[:, ind_state]
            stats = np.load(stats_path, allow_pickle=True)
            keys = ["speed", "eyerad"]
            normed = []
            for i, key in enumerate(keys):
                val = self.behavior_state[:, i]
                if normalize_behavior == "zscore":
                    val = (val - stats[key].item()["mean"]) / (stats[key].item()["std"] + 1e-8)
                elif normalize_behavior == "minmax":
                    val = (val - stats[key].item()["min"]) / (
                        stats[key].item()["max"] - stats[key].item()["min"] + 1e-8
                    )
                normed.append(val)
            self.behavior_state = np.stack(normed, axis=1)

        elif normalize_behavior and self.behav_mode == "orig_velo":
            orig_state = behavior_var[:, ind_state]
            velo_state = behavior_var_diff[:, -1][:, np.newaxis]
            self.behavior_state = np.concatenate([orig_state, velo_state], axis=1)
            stats = np.load(stats_path, allow_pickle=True)
            keys = ["speed", "eyerad", "eyerad_diff"]
            normed = []
            for i, key in enumerate(keys):
                val = self.behavior_state[:, i]
                if normalize_behavior == "zscore":
                    val = (val - stats[key].item()["mean"]) / (stats[key].item()["std"] + 1e-8)
                elif normalize_behavior == "minmax":
                    val = (val - stats[key].item()["min"]) / (
                        stats[key].item()["max"] - stats[key].item()["min"] + 1e-8
                    )
                normed.append(val)
            self.behavior_state = np.stack(normed, axis=1)

        elif normalize_behavior and self.behav_mode == "orig_all_behave":
            self.behavior_state = behavior_var
            stats = np.load(stats_path, allow_pickle=True)
            normed = []
            for i, key in enumerate(behav_key_list):
                val = self.behavior_state[:, i]
                if normalize_behavior == "zscore":
                    val = (val - stats[key].item()["mean"]) / (stats[key].item()["std"] + 1e-8)
                elif normalize_behavior == "minmax":
                    val = (val - stats[key].item()["min"]) / (
                        stats[key].item()["max"] - stats[key].item()["min"] + 1e-8
                    )
                normed.append(val)
            self.behavior_state = np.stack(normed, axis=1)

        elif normalize_behavior and self.behav_mode == "orig_all_behave_velo":
            keys = [
                "speed", "pitch", "roll", "phi", "th", "eyerad",
                "pitch_diff", "roll_diff", "phi_diff", "th_diff", "eyerad_diff",
            ]
            orig_state = behavior_var
            velo_state = behavior_var_diff
            self.behavior_state = np.concatenate([orig_state, velo_state], axis=1)
            stats = np.load(stats_path, allow_pickle=True)
            normed = []
            for i, key in enumerate(keys):
                val = self.behavior_state[:, i]
                if normalize_behavior == "zscore":
                    val = (val - stats[key].item()["mean"]) / (stats[key].item()["std"] + 1e-8)
                elif normalize_behavior == "minmax":
                    val = (val - stats[key].item()["min"]) / (
                        stats[key].item()["max"] - stats[key].item()["min"] + 1e-8
                    )
                normed.append(val)
            self.behavior_state = np.stack(normed, axis=1)

        else:
            # No normalization
            self.behavior_state = behavior_var[:, ind_state]

        # --- opt-in behavioural-state ablation controls (default OFF) ----------------------
        # V1TWIN_STATE_MODE = "shuffle" | "zero"  (see REVIEW/model_ablation_controls.md)
        # Acts ONLY on behavior_state (the FiLM / behavioural-LSTM input). behavior_vision —
        # the shifter's eye/head-pose input — is deliberately left untouched, so visual
        # encoding is identical and any change is attributable to behavioural information.
        # "shuffle" rolls the state by half the segment, preserving each variable's marginal
        # distribution, its autocorrelation and the cross-variable covariance, destroying only
        # the behaviour<->(vision, spikes) pairing.
        # V1TWIN_SHUFFLE_VARS (optional, with V1TWIN_STATE_MODE=shuffle): comma-separated behaviour names
        # to roll, e.g. "speed" for the locomotion-only control. Empty = roll all state columns (the
        # original all-6 shuffle). Named columns are matched against this mode's state-column order.
        _state_mode = os.environ.get("V1TWIN_STATE_MODE", "").lower()
        _shuffle_vars = [v.strip() for v in os.environ.get("V1TWIN_SHUFFLE_VARS", "").split(",") if v.strip()]
        if _state_mode == "shuffle":
            _shift = self.behavior_state.shape[0] // 2
            if _shuffle_vars:
                if self.behav_mode in ("orig_all_behave", "orig_all_behave_velo"):
                    _state_names = list(behav_key_list)
                elif self.behav_mode in ("orig", "orig_velo"):
                    _state_names = ["speed", "eyerad"]
                else:
                    _state_names = list(behav_key_list)
                _cols = [_state_names.index(v) for v in _shuffle_vars]   # KeyError-by-ValueError if misspelled
                for _c in _cols:
                    self.behavior_state[:, _c] = np.roll(self.behavior_state[:, _c], _shift, axis=0)
                self._shuffled_cols = _cols
            else:
                self.behavior_state = np.roll(self.behavior_state, _shift, axis=0)
                self._shuffled_cols = list(range(self.behavior_state.shape[1]))
        elif _state_mode == "zero":
            self.behavior_state = np.zeros_like(self.behavior_state)

    def __len__(self):
        len_block = self.seq_len + self.predict_offset
        return self.images.shape[0] - len_block + 1

    def __getitem__(self, idx):
        current_frame = torch.tensor(
            self.images[idx : idx + self.seq_len], dtype=torch.float
        )
        current_behavior_var_vision = torch.tensor(
            self.behavior_vision[idx : idx + self.seq_len], dtype=torch.float
        )
        current_behavior_var_state = torch.tensor(
            self.behavior_state[idx : idx + self.seq_len], dtype=torch.float
        )
        neural_spikes = torch.tensor(
            self.nsp[idx + self.seq_len - 1 + self.predict_offset], dtype=torch.float
        )
        return current_frame, current_behavior_var_vision, current_behavior_var_state, neural_spikes, self.file_id
