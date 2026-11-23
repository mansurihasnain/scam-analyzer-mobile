"""
Audio deepfake detector — integrated from mlvanguards/fraud-audio-detection.

Architecture: Pretrained ResNet18 backbone (1-channel Mel spectrogram input) +
bidirectional GRU temporal modeling + attention pooling + binary classification
head. Reports 95–97% precision/recall on ASV Spoof 2019 + Orpheus-generated data.

Plugged into Stage 1A of the mobile pipeline as a parallel "Deepfake Spoof Score"
vector (cognitive design notes §5: Mrkomiljon/voiceguard integration). Runs on the
first 3–5 seconds of isolated caller audio.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class AttentionPool(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.attn = nn.Linear(in_dim, 1)

    def forward(self, x):  # x: [B, T, D]
        scores = self.attn(x)  # [B, T, 1]
        weights = F.softmax(scores, dim=1)  # [B, T, 1]
        return (weights * x).sum(dim=1)  # [B, D]


class CRNNWithAttn(nn.Module):
    """ResNet18 + Bi-GRU + attention pooling binary real/fake audio classifier."""

    def __init__(
        self,
        pretrained: bool = True,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        resnet = models.resnet18(weights="DEFAULT" if pretrained else None)
        # Adapt first conv to accept 2-channel (mono->stereo) Mel input
        w = resnet.conv1.weight.data.clone()
        resnet.conv1 = nn.Conv2d(
            2, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        with torch.no_grad():
            resnet.conv1.weight.data[:, 0] = w[:, 0]
        # Remove final pooling & fc -> [B, 512, F', T']
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.gru = nn.GRU(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_pool = AttentionPool(hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):  # x: [B, 2, F, T]
        feat = self.backbone(x)  # [B, 512, F', T']
        feat = feat.mean(dim=2)  # collapse freq -> [B, 512, T']
        feat = feat.permute(0, 2, 1)  # [B, T', 512]
        out, _ = self.gru(feat)  # [B, T', 2*hidden]
        pooled = self.attn_pool(out)  # [B, 2*hidden]
        return self.classifier(pooled)  # [B, 1]
