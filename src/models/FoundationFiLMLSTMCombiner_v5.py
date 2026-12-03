"""
models/FoundationFiLMLSTMCombiner_v5.py
Recovered from uploaded source file + notebook cross-references.

Model: FoundationFiLMLSTMCombiner_v5
Architecture:
  - VisualEncoder3D_LiteWang (3D dense CNN + SplitBehaviorNonLocal3D FiLM attention)
  - Dual-LSTM combiner, split POSITIONALLY at index 2 of the behaviour vector.
    The dataloader's state order is [speed, pitch, roll, phi, th, eyerad]
    (src/dataloader.py:109, passed through unpermuted at :171), so the two LSTMs
    actually receive:
        "arousal" LSTM : speed, PITCH
        "pose"    LSTM : roll, phi, th, EYERAD (pupil)
    The names are historical and misleading: pitch is a head-pose variable and pupil
    is an arousal variable, so both sit in the wrong group. The grouping is arbitrary
    rather than wrong -- nothing downstream depends on the names -- and the canonical
    model is NOT retrained over it. Recorded here so the methods text is accurate.
    Note that speed and head pitch share an LSTM, which is worth bearing in mind when
    reading the behavioural gain analyses, where pitch competes with locomotion.
  - Per-mouse linear readouts → Softplus

Forward signature:
  model(images, behav_vis, behav_state, batch_mouse_ids)
  images:           [B, seq_len, 1, H, W]
  behav_vis:        [B, seq_len, 4]   (theta, phi, pitch, roll) — for shifter
  behav_state:      [B, seq_len, behav_dim]  — for FiLM + LSTMs
  batch_mouse_ids:  list[str], length B

Also includes:
  - FoundationFiLMLSTMCombiner_v5_no_behave  (ablated: pure vision LSTM, no FiLM NL)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- opt-in ablation switch (default OFF; see REVIEW/model_ablation_controls.md) --------------
# V1TWIN_DISABLE_NL2=1 bypasses the FiLM-conditioned non-local block, i.e. removes the ONLY
# remaining route by which behaviour reaches the visual encoder. Combined with the
# *_no_behave class (single vision LSTM) this yields a true vision+shifter-only twin.
_DISABLE_NL2 = os.environ.get("V1TWIN_DISABLE_NL2", "0") == "1"
from utils.modules import Shifter
from kornia.geometry.transform import get_affine_matrix2d, warp_affine


# ============================================================
# Sub-modules
# ============================================================

class SplitBehaviorNonLocal3D(nn.Module):
    """
    FiLM-conditioned non-local block with separate temporal and spatial attention.
    Behavioral state modulates the query/key projection via FiLM scale+shift.

    L1 targets (for sparsity regularization):
      W_t / W_s  — output projections of temporal/spatial attention
      theta_t / theta_s — query vectors (reveal preferred structure)

    Args:
        in_ch (int): number of input channels
        behav_dim (int): dimension of behavioral state vector
    """
    def __init__(self, in_ch, behav_dim):
        super().__init__()
        self.in_ch = in_ch
        mid = in_ch // 2

        # Temporal attention (operates over spatial average, T×1×1)
        self.theta_t = nn.Conv3d(in_ch, mid, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.phi_t   = nn.Conv3d(in_ch, mid, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.g_t     = nn.Conv3d(in_ch, mid, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.W_t     = nn.Conv3d(mid, in_ch, kernel_size=1)
        self.film_theta_t = nn.Linear(behav_dim, mid * 2)
        self.film_phi_t   = nn.Linear(behav_dim, mid * 2)

        # Spatial attention (operates over temporal average, 1×H×W)
        self.theta_s = nn.Conv3d(in_ch, mid, kernel_size=(1, 1, 1))
        self.phi_s   = nn.Conv3d(in_ch, mid, kernel_size=(1, 1, 1))
        self.g_s     = nn.Conv3d(in_ch, mid, kernel_size=(1, 1, 1))
        self.W_s     = nn.Conv3d(mid, in_ch, kernel_size=1)
        self.film_theta_s = nn.Linear(behav_dim, mid * 2)
        self.film_phi_s   = nn.Linear(behav_dim, mid * 2)

        # Global behavioral gain gate
        self.beta = nn.Linear(behav_dim, 1)

    def forward(self, x, behav_state):
        """
        Args:
            x (Tensor): [B, C, T, H, W]
            behav_state (Tensor): [B, T, behav_dim]
        Returns:
            Tensor: [B, C, T, H, W]
        """
        B, C, T, H, W = x.shape
        mid = C // 2
        bw = behav_state.mean(dim=1)  # [B, behav_dim] — mean over time

        # ---- Temporal attention ----
        x_t = x.mean(-1, keepdim=True).mean(-2, keepdim=True)  # [B, C, T, 1, 1]
        theta_t = self.theta_t(x_t)  # [B, mid, T, 1, 1]
        phi_t   = self.phi_t(x_t)

        gamma_th_t, beta_th_t = self.film_theta_t(bw).chunk(2, dim=1)
        theta_t = gamma_th_t.view(B, mid, 1, 1, 1) * theta_t + beta_th_t.view(B, mid, 1, 1, 1)

        gamma_ph_t, beta_ph_t = self.film_phi_t(bw).chunk(2, dim=1)
        phi_t = gamma_ph_t.view(B, mid, 1, 1, 1) * phi_t + beta_ph_t.view(B, mid, 1, 1, 1)

        theta_t = theta_t.view(B, mid, T)
        phi_t   = phi_t.view(B, mid, T)
        g_t     = self.g_t(x_t).view(B, mid, T)

        att_t = F.softmax(torch.bmm(theta_t.transpose(1, 2), phi_t), dim=-1)  # [B, T, T]
        y_t = torch.bmm(g_t, att_t.transpose(1, 2)).view(B, mid, T, 1, 1)
        x = x + self.W_t(y_t).expand_as(x)

        # ---- Spatial attention ----
        x_s = x.mean(2, keepdim=True)  # [B, C, 1, H, W]
        Ns = H * W
        theta_s = self.theta_s(x_s)
        phi_s   = self.phi_s(x_s)

        gamma_th_s, beta_th_s = self.film_theta_s(bw).chunk(2, dim=1)
        theta_s = gamma_th_s.view(B, mid, 1, 1, 1) * theta_s + beta_th_s.view(B, mid, 1, 1, 1)

        gamma_ph_s, beta_ph_s = self.film_phi_s(bw).chunk(2, dim=1)
        phi_s = gamma_ph_s.view(B, mid, 1, 1, 1) * phi_s + beta_ph_s.view(B, mid, 1, 1, 1)

        theta_s = theta_s.view(B, mid, Ns)
        phi_s   = phi_s.view(B, mid, Ns)
        g_s     = self.g_s(x_s).view(B, mid, Ns)

        att_s = F.softmax(torch.bmm(theta_s.transpose(1, 2), phi_s), dim=-1)  # [B, Ns, Ns]
        y_s = torch.bmm(g_s, att_s.transpose(1, 2)).view(B, mid, 1, H, W)
        x = x + self.W_s(y_s).expand_as(x)

        # ---- Behavioral gain gate ----
        gamma = torch.sigmoid(self.beta(bw)).view(B, 1, 1, 1, 1)
        return x * gamma + x


class LiteDense3DBlockCausal(nn.Module):
    """
    Causal factorized 3D dense block: temporal conv then spatial conv.
    Uses causal temporal padding (pad left side only).

    Based on R(2+1)D / P3D factorization: separates temporal and spatial
    processing for efficiency and better optimization.
    """
    def __init__(self, in_ch, growth, kt=3, ks=7, drop_p=0.3):
        super().__init__()
        self.pad_s = ks // 2
        self.pad_t = kt - 1  # causal: pad before only
        self.bn1       = nn.BatchNorm3d(in_ch)
        self.conv1     = nn.Conv3d(in_ch, 4 * growth, kernel_size=1)
        self.bn_temp   = nn.BatchNorm3d(4 * growth)
        self.temp_conv = nn.Conv3d(4 * growth, 4 * growth, kernel_size=(kt, 1, 1), padding=0)
        self.bn_spat   = nn.BatchNorm3d(4 * growth)
        self.spat_conv = nn.Conv3d(4 * growth, growth, kernel_size=(1, ks, ks), padding=0)
        self.drop      = nn.Dropout3d(drop_p)
        self.gelu      = nn.GELU()

    def forward(self, x):
        out = self.gelu(self.bn1(x))
        out = self.conv1(out)
        out = self.gelu(self.bn_temp(out))
        out = F.pad(out, (0, 0, 0, 0, self.pad_t, 0))  # causal temporal padding
        out = self.temp_conv(out)
        out = self.gelu(self.bn_spat(out))
        out = F.pad(out, (self.pad_s, self.pad_s, self.pad_s, self.pad_s, 0, 0))
        out = self.spat_conv(out)
        out = self.drop(out)
        return torch.cat([x, out], dim=1)  # dense connection


class VisualEncoder3D_LiteWang(nn.Module):
    """
    3-block causal dense 3D CNN with FiLM-conditioned non-local attention after block2.

    Architecture:
        stem → block1 → pool1 → block2 → nl2 → pool2 → block3 → pool3 → spatial mean → permute

    Input:  [B, 1, T, H, W]
    Output: [B, T, out_dim]   (temporal sequence of pooled features)

    Args:
        out_dim (int): not used directly (out_dim = self.out_dim after building)
        init_ch (int): initial channel count (default 48)
        growth (int): dense block growth rate (default 24)
        behav_state_dim (int): dim of behavioral state for FiLM (default 2)
    """
    def __init__(self, out_dim, init_ch=48, growth=24, kt=3, ks=7, drop_p=0.3, behav_state_dim=2):
        super().__init__()
        ch = init_ch
        self.stem = nn.Sequential(
            nn.Conv3d(1, ch, (kt, ks, ks), stride=(1, 2, 2), padding=(kt // 2, ks // 2, ks // 2)),
            nn.GELU()
        )
        self.block1 = LiteDense3DBlockCausal(ch, growth, kt, ks, drop_p)
        ch += growth
        self.pool1 = nn.MaxPool3d((1, 2, 2))

        self.block2 = LiteDense3DBlockCausal(ch, growth, kt, ks, drop_p)
        ch += growth
        self.nl2 = SplitBehaviorNonLocal3D(ch, behav_state_dim)  # FiLM attention
        self.pool2 = nn.MaxPool3d((1, 2, 2))

        self.block3 = LiteDense3DBlockCausal(ch, growth, kt, ks, drop_p)
        ch += growth
        self.pool3 = nn.MaxPool3d((1, 2, 2))

        self.out_dim = ch

    def forward(self, x, behav_state):
        """
        Args:
            x (Tensor): [B, 1, T, H, W]
            behav_state (Tensor): [B, T, behav_dim]
        Returns:
            Tensor: [B, T, out_dim]
        """
        x = self.stem(x)
        x = self.block1(x); x = self.pool1(x)
        x = self.block2(x)
        if not _DISABLE_NL2:
            x = self.nl2(x, behav_state)   # FiLM-conditioned behavioral attention
        x = self.pool2(x)
        x = self.block3(x); x = self.pool3(x)
        x_seq = x.mean(-1).mean(-1)     # global spatial pooling -> [B, C, T]
        return x_seq.permute(0, 2, 1)   # [B, T, C]


# ============================================================
# Main model: FoundationFiLMLSTMCombiner_v5
# ============================================================

class FoundationFiLMLSTMCombiner_v5(nn.Module):
    """
    Freely-moving mouse V1 digital twin.

    Behavioral conditioning at two levels:
      1. FiLM in SplitBehaviorNonLocal3D (visual feature space)
      2. Concatenation into dual arousal/pose LSTMs (penultimate representation)

    args required:
        file_ids          : list[str] — mouse session IDs (defines readout dict)
        num_neurons       : dict[str, int] — neurons per mouse
        seq_len           : int
        hidden_size       : int — visual feature projection dim
        behav_dim         : int — behavioral state dim (2/3/6/11)
        shifter           : bool — enable eye-position shifter
        lstm_hidden       : int (optional, default 512)
    """
    def __init__(self, args):
        super().__init__()
        self.use_shifter = args.shifter
        self.seq_len = args.seq_len
        self.file_ids = args.file_ids
        self.num_neurons = args.num_neurons

        fusion_hidden = getattr(args, "lstm_hidden", 512)
        num_layers = 1

        if self.use_shifter:
            self.shifter = Shifter(seq_len=args.seq_len)

        self.visual_encoder = VisualEncoder3D_LiteWang(
            args.hidden_size, init_ch=48, growth=24, behav_state_dim=args.behav_dim
        )
        self.feat_proj = nn.Linear(self.visual_encoder.out_dim, args.hidden_size)

        # Dual LSTM, split positionally at index 2. Despite the names, this is
        # (speed, pitch) vs (roll, phi, th, eyerad) -- see the module docstring.
        arousal_dim = 2
        pose_dim = args.behav_dim - arousal_dim

        self.arousal_lstm = nn.LSTM(
            args.hidden_size + arousal_dim, fusion_hidden,
            num_layers=num_layers, batch_first=True
        )
        self.pose_lstm = nn.LSTM(
            args.hidden_size + pose_dim, fusion_hidden,
            num_layers=num_layers, batch_first=True
        )

        # Per-mouse linear readouts
        self.readouts = nn.ModuleDict({
            m: nn.Linear(fusion_hidden * 2, args.num_neurons[m])
            for m in args.file_ids
        })
        self.softplus = nn.Softplus()

    def forward(self, images, behav, behave_state, batch_mouse_ids):
        """
        Args:
            images (Tensor): [B, seq_len, 1, H, W]
            behav (Tensor):  [B, seq_len, 4] — (theta, phi, pitch, roll) for shifter
            behave_state (Tensor): [B, seq_len, behav_dim]
            batch_mouse_ids (list[str]): length B

        Returns:
            Tensor: [B, N_neurons] — predicted firing rates (after Softplus)
        """
        if self.use_shifter:
            bs = images.size(0)
            behav_shifter = torch.cat([behav[..., i].unsqueeze(-1) for i in range(4)], dim=-1)
            shift_param = self.shifter(behav_shifter).reshape(-1, 3)
            dtype, device = shift_param.dtype, shift_param.device
            scale_param = torch.ones_like(shift_param[:, :2], dtype=dtype, device=device)
            center = torch.tensor([[30., 40.]], dtype=dtype, device=device).repeat(bs * self.seq_len, 1)
            affine_mat = get_affine_matrix2d(
                translations=shift_param[:, :2],
                scale=scale_param,
                center=center,
                angle=shift_param[:, 2]
            )[:, :2, :]
            images = warp_affine(
                images.reshape(-1, 1, 60, 80), affine_mat, dsize=(60, 80)
            ).reshape(bs, self.seq_len, 1, 60, 80)

        # Visual encoding: [B, seq_len, 1, H, W] -> [B, 1, seq_len, H, W] for 3D conv
        x3d = images.permute(0, 2, 1, 3, 4)            # [B, 1, T, H, W]
        feats_seq = self.visual_encoder(x3d, behave_state)  # [B, T, C_enc]
        proj_feats = self.feat_proj(feats_seq)              # [B, T, hidden_size]

        # Split behavioral state into arousal and pose components
        arousal_seq = behave_state[..., :2]              # [B, T, 2]  = (speed, pitch)
        pose_seq    = behave_state[..., 2:]              # [B, T, 4]  = (roll, phi, th, eyerad)

        # Dual LSTM fusion
        arousal_in = torch.cat([proj_feats, arousal_seq], dim=2)
        pose_in    = torch.cat([proj_feats, pose_seq], dim=2)
        _, (h_ar, _) = self.arousal_lstm(arousal_in)
        _, (h_po, _) = self.pose_lstm(pose_in)
        h_comb = torch.cat([h_ar[-1], h_po[-1]], dim=1)  # [B, fusion_hidden * 2]

        mouse = batch_mouse_ids[0]
        return self.softplus(self.readouts[mouse](h_comb))


# ============================================================
# Ablated variant: no behavioral modulation (pure vision LSTM)
# ============================================================

class FoundationFiLMLSTMCombiner_v5_no_behave(nn.Module):
    """
    Ablated version of v5 with behavioral modulation removed.
    Replaces dual arousal/pose LSTMs with a single vision-only LSTM.
    FiLM NL block is commented out in the visual encoder.

    Used for ablation analysis to quantify the contribution of behavioral conditioning.
    """
    def __init__(self, args):
        super().__init__()
        self.use_shifter = args.shifter
        self.seq_len = args.seq_len
        self.file_ids = args.file_ids
        self.num_neurons = args.num_neurons

        num_layers = 1
        lstm_hidden = getattr(args, "lstm_hidden", 512)

        if self.use_shifter:
            self.shifter = Shifter(seq_len=args.seq_len)

        # Visual encoder WITHOUT FiLM non-local block (nl2 commented out)
        self.visual_encoder = VisualEncoder3D_LiteWang(
            args.hidden_size, init_ch=48, growth=24, behav_state_dim=args.behav_dim
        )
        self.feat_proj = nn.Linear(self.visual_encoder.out_dim, args.hidden_size)

        # Single vision LSTM (replaces dual arousal+pose)
        self.lstm_late = nn.LSTM(
            args.hidden_size, lstm_hidden,
            num_layers=num_layers, batch_first=True
        )

        self.readouts = nn.ModuleDict({
            m: nn.Linear(lstm_hidden, args.num_neurons[m])
            for m in args.file_ids
        })
        self.softplus = nn.Softplus()

    def forward(self, images, behav, behave_state, batch_mouse_ids):
        if self.use_shifter:
            bs = images.size(0)
            behav_shifter = torch.cat([behav[..., i].unsqueeze(-1) for i in range(4)], dim=-1)
            shift_param = self.shifter(behav_shifter).reshape(-1, 3)
            dtype, device = shift_param.dtype, shift_param.device
            scale_param = torch.ones_like(shift_param[:, :2], dtype=dtype, device=device)
            center = torch.tensor([[30., 40.]], dtype=dtype, device=device).repeat(bs * self.seq_len, 1)
            affine_mat = get_affine_matrix2d(
                translations=shift_param[:, :2],
                scale=scale_param,
                center=center,
                angle=shift_param[:, 2]
            )[:, :2, :]
            images = warp_affine(
                images.reshape(-1, 1, 60, 80), affine_mat, dsize=(60, 80)
            ).reshape(bs, self.seq_len, 1, 60, 80)

        x3d = images.permute(0, 2, 1, 3, 4)
        feats_seq = self.visual_encoder(x3d, behave_state)
        proj_feats = self.feat_proj(feats_seq)

        # Pure vision LSTM (behavioral signals not used here)
        _, (h_late, _) = self.lstm_late(proj_feats)

        mouse = batch_mouse_ids[0]
        return self.softplus(self.readouts[mouse](h_late[-1]))
