"""
Isolated sign recognition: landmark sequence of one sign -> word.
TCN -> BiGRU -> attention pooling over time -> linear classifier.
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Optional
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ModelConfig
from models.tcn import TCNEncoder


class SignClassifier(nn.Module):
    """
    Classify a whole clip as one of num_classes word signs. Attention pooling
    lets the model weight the frames where the sign happens over the frames
    where the hands rest.
    """

    def __init__(self, config: ModelConfig, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        gru = config.bigru

        self.tcn = TCNEncoder(config.tcn)
        self.gru = nn.GRU(
            input_size=gru.input_size,
            hidden_size=gru.hidden_size,
            num_layers=gru.num_layers,
            dropout=gru.dropout if gru.num_layers > 1 else 0.0,
            bidirectional=gru.bidirectional,
            batch_first=True,
        )
        out_size = gru.hidden_size * (2 if gru.bidirectional else 1)
        self.attention = nn.Linear(out_size, 1)
        self.dropout = nn.Dropout(gru.dropout)
        self.classifier = nn.Linear(out_size, num_classes)

    def forward(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            features: (batch, time, feature_dim)
            lengths: (batch,) number of real frames per clip
        Returns:
            logits: (batch, num_classes)
        """
        x = self.tcn(features, lengths)
        T = x.size(1)
        if lengths is None:
            x, _ = self.gru(x)
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        else:
            packed = pack_padded_sequence(x, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
            x, _ = self.gru(packed)
            x, _ = pad_packed_sequence(x, batch_first=True, total_length=T)
            mask = torch.arange(T, device=x.device)[None, :] < lengths[:, None].to(x.device)

        scores = self.attention(x).squeeze(-1).float()
        scores = scores.masked_fill(~mask, float('-inf'))
        weights = torch.softmax(scores, dim=1).to(x.dtype)  # (B, T)
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return self.classifier(self.dropout(pooled)).float()
