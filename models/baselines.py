"""
Ablation / baseline sign classifiers for the paper. Same input and output as
SignClassifier (landmark sequence of one sign -> word) so they train with the
same code (run_ablation.py).

Variants:
    full            TCN -> BiGRU -> attention pooling   (the proposed model, SignClassifier)
    no_attention    TCN -> BiGRU -> mean pooling        (is attention pooling useful?)
    no_tcn          linear projection -> BiGRU -> attention   (is the TCN useful?)
    no_gru          TCN -> attention pooling            (is the BiGRU useful?)
    gru_baseline    linear projection -> BiGRU -> last states (plain recurrent baseline)
    mlp_baseline    mean over time of the projected frames -> MLP (no temporal modelling)
"""

import os
import sys
from typing import Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ModelConfig
from models.sign_classifier import SignClassifier
from models.tcn import TCNEncoder

VARIANTS = ["full", "no_attention", "no_tcn", "no_gru", "gru_baseline", "mlp_baseline"]


def _masked_mean(x: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
    if lengths is None:
        return x.mean(dim=1)
    mask = (torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None].to(x.device)).unsqueeze(-1)
    return (x * mask).sum(1) / mask.sum(1).clamp(min=1)


class AblationClassifier(nn.Module):
    def __init__(self, config: ModelConfig, num_classes: int, variant: str):
        super().__init__()
        if variant not in VARIANTS or variant == "full":
            raise ValueError(f"variant must be one of {VARIANTS[1:]} (use SignClassifier for 'full')")
        self.variant = variant
        hid = config.tcn.hidden_size
        gru = config.bigru

        self.use_tcn = variant in ("no_attention", "no_gru")
        self.use_gru = variant in ("no_attention", "no_tcn", "gru_baseline")
        self.pool = {"no_attention": "mean", "no_tcn": "attn", "no_gru": "attn",
                     "gru_baseline": "last", "mlp_baseline": "mean"}[variant]

        if self.use_tcn:
            self.tcn = TCNEncoder(config.tcn)
        else:
            self.proj = nn.Sequential(nn.LayerNorm(config.tcn.input_size), nn.Linear(config.tcn.input_size, hid),
                                      nn.ReLU(), nn.Dropout(gru.dropout))
        out = hid
        if self.use_gru:
            self.gru = nn.GRU(hid, gru.hidden_size, num_layers=gru.num_layers,
                              dropout=gru.dropout if gru.num_layers > 1 else 0.0,
                              bidirectional=gru.bidirectional, batch_first=True)
            out = gru.hidden_size * (2 if gru.bidirectional else 1)
        self.attention = nn.Linear(out, 1) if self.pool == "attn" else None
        self.dropout = nn.Dropout(gru.dropout)
        self.classifier = nn.Linear(out, num_classes)

    def forward(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.tcn(features, lengths) if self.use_tcn else self.proj(features)
        T = x.size(1)
        last = None
        if self.use_gru:
            if lengths is None:
                x, h = self.gru(x)
            else:
                packed = pack_padded_sequence(x, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
                x, h = self.gru(packed)
                x, _ = pad_packed_sequence(x, batch_first=True, total_length=T)
            if self.gru.bidirectional:
                last = torch.cat([h[-2], h[-1]], dim=1)
            else:
                last = h[-1]

        if self.pool == "attn":
            mask = (torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if lengths is None
                    else torch.arange(T, device=x.device)[None, :] < lengths[:, None].to(x.device))
            scores = self.attention(x).squeeze(-1).float().masked_fill(~mask, float('-inf'))
            pooled = torch.bmm(torch.softmax(scores, dim=1).to(x.dtype).unsqueeze(1), x).squeeze(1)
        elif self.pool == "last":
            pooled = last
        else:
            pooled = _masked_mean(x, lengths)
        return self.classifier(self.dropout(pooled)).float()


def build_classifier(config: ModelConfig, num_classes: int, variant: str) -> nn.Module:
    if variant == "full":
        return SignClassifier(config, num_classes)
    return AblationClassifier(config, num_classes, variant)
