"""
utils/modules.py
Shared neural network modules.

Shifter: learned affine transform that corrects for eye/head position,
mapping (theta, phi, pitch, roll) → (tx, ty, angle) per frame.

Recovered from 3_2C_2DConvRNN_full_recurrence_TrainEval_GaussianReadout.ipynb.
"""

import torch
import torch.nn as nn


class Shifter(nn.Module):
    def __init__(self, input_dim=4, output_dim=3, hidden_dim=256, seq_len=5):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.layers = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),
        )
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        x = x.reshape(-1, self.input_dim)
        x = self.layers(x)
        x0 = (x[..., 0] + self.bias[0]) * 80 / 5.5
        x1 = (x[..., 1] + self.bias[1]) * 60 / 5.5
        x2 = (x[..., 2] + self.bias[2]) * 180 / 4
        x = torch.stack([x0, x1, x2], dim=-1)
        x = x.reshape(-1, self.seq_len, self.output_dim)
        return x


def apply_shifter(shifter, images, behav, seq_len):
    """Warp a frame sequence by the Shifter's predicted per-frame affine transform.

    Factored out of FoundationFiLMLSTMCombiner_v5.forward (which keeps its own inline copy,
    untouched, so the canonical model's code path is unchanged). Used by the alternative
    architectures in src/models/.

    Args:
        shifter (Shifter): the shifter module.
        images (Tensor): [B, seq_len, 1, 60, 80]
        behav (Tensor):  [B, seq_len, 4] — (theta, phi, pitch, roll)
        seq_len (int): frames per sample.

    Returns:
        Tensor: [B, seq_len, 1, 60, 80], warped.
    """
    from kornia.geometry.transform import get_affine_matrix2d, warp_affine

    bs = images.size(0)
    behav_shifter = torch.cat([behav[..., i].unsqueeze(-1) for i in range(4)], dim=-1)
    shift_param = shifter(behav_shifter).reshape(-1, 3)
    dtype, device = shift_param.dtype, shift_param.device
    scale_param = torch.ones_like(shift_param[:, :2], dtype=dtype, device=device)
    center = torch.tensor([[30., 40.]], dtype=dtype, device=device).repeat(bs * seq_len, 1)
    affine_mat = get_affine_matrix2d(
        translations=shift_param[:, :2],
        scale=scale_param,
        center=center,
        angle=shift_param[:, 2],
    )[:, :2, :]
    return warp_affine(
        images.reshape(-1, 1, 60, 80), affine_mat, dsize=(60, 80)
    ).reshape(bs, seq_len, 1, 60, 80)
