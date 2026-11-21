"""
Temporal Convolutional Network (TCN) encoder for landmark sequences.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TCNConfig


class CausalConv1d(nn.Module):
    """
    Dilated 1D convolution that keeps the sequence length.

    causal=True pads only on the left (output at t sees inputs <= t);
    causal=False pads symmetrically, which is better for offline recognition
    where the whole video is available.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int = 1, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.total_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, time)"""
        if self.causal:
            x = F.pad(x, (self.total_padding, 0))
        else:
            left = self.total_padding // 2
            x = F.pad(x, (left, self.total_padding - left))
        return self.conv(x)


class TCNBlock(nn.Module):
    """
    Residual TCN block: two dilated convolutions with normalisation,
    ReLU and dropout, plus a (1x1-projected if needed) skip connection.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 dilation: int = 1, dropout: float = 0.2, use_batch_norm: bool = True,
                 causal: bool = False):
        super().__init__()
        norm = (lambda c: nn.BatchNorm1d(c)) if use_batch_norm else (lambda c: nn.GroupNorm(1, c))

        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation, causal)
        self.norm1 = norm(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation, causal)
        self.norm2 = norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.residual = (nn.Conv1d(in_channels, out_channels, 1)
                         if in_channels != out_channels else nn.Identity())

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (batch, channels, time); mask: (batch, 1, time) with 1 for real frames.
        Padding is re-zeroed after each conv so it doesn't leak into real frames.
        """
        out = self.dropout(F.relu(self.norm1(self.conv1(x))))
        if mask is not None:
            out = out * mask
        out = self.dropout(F.relu(self.norm2(self.conv2(out))))
        out = F.relu(out + self.residual(x))
        if mask is not None:
            out = out * mask
        return out


class TCNEncoder(nn.Module):
    """
    Stack of TCN blocks with increasing dilation.
    Input (batch, time, input_size) -> output (batch, time, hidden_size).
    """

    def __init__(self, config: TCNConfig, use_checkpointing: bool = False):
        super().__init__()
        self.config = config
        self.use_checkpointing = use_checkpointing

        self.input_norm = nn.LayerNorm(config.input_size)
        self.input_projection = nn.Linear(config.input_size, config.hidden_size)

        dilations = list(config.dilation_rates)[:config.num_layers]
        self.blocks = nn.ModuleList([
            TCNBlock(config.hidden_size, config.hidden_size, config.kernel_size, d,
                     config.dropout, config.use_batch_norm, causal=False)
            for d in dilations
        ])

        # Each block has two convs of kernel k and dilation d
        self.receptive_field = 1 + sum(2 * (config.kernel_size - 1) * d for d in dilations)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = None
        if lengths is not None:
            time = torch.arange(x.size(1), device=x.device)
            mask = (time[None, :] < lengths[:, None].to(x.device)).unsqueeze(1).to(x.dtype)

        x = self.input_projection(self.input_norm(x))  # (B, T, H)
        x = x.transpose(1, 2)  # (B, H, T)
        if mask is not None:
            x = x * mask

        for block in self.blocks:
            if self.use_checkpointing and self.training and x.requires_grad:
                x = checkpoint(block, x, mask, use_reentrant=False)
            else:
                x = block(x, mask)

        return x.transpose(1, 2)  # (B, T, H)
