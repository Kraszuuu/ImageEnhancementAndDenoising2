"""Compact U-Net for low-light enhancement, denoising, and joint restoration."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm_groups(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_norm_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_norm_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.conv = ConvBlock(out_channels, out_channels, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.down(x))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class CompactUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        depth: int = 3,
        dropout: float = 0.1,
        residual: bool = True,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.base_channels = int(base_channels)
        self.depth = int(depth)
        self.dropout = float(dropout)
        self.residual = bool(residual)
        self.alignment = 2 ** self.depth

        channels = [self.base_channels * (2**level) for level in range(self.depth + 1)]
        self.stem = ConvBlock(in_channels, channels[0], self.dropout)
        self.downs = nn.ModuleList(
            [
                DownBlock(channels[level], channels[level + 1], self.dropout)
                for level in range(self.depth)
            ]
        )
        self.bottleneck = ConvBlock(channels[-1], channels[-1], self.dropout)
        decoder_channels = list(reversed(channels[:-1]))
        self.ups = nn.ModuleList()
        in_ch = channels[-1]
        for skip_ch, out_ch in zip(reversed(channels[:-1]), decoder_channels):
            self.ups.append(UpBlock(in_ch, skip_ch, out_ch, self.dropout))
            in_ch = out_ch
        self.head = nn.Conv2d(channels[0], out_channels, kernel_size=1)

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        height, width = x.shape[-2], x.shape[-1]
        pad_h = (-height) % self.alignment
        pad_w = (-width) % self.alignment
        if pad_h or pad_w:
            if pad_h < height and pad_w < width:
                mode = "reflect"
            else:
                mode = "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        return x, height, width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_tensor = x
        x, height, width = self._pad(x)
        encoder_features = [self.stem(x)]
        for down in self.downs:
            encoder_features.append(down(encoder_features[-1]))
        x = self.bottleneck(encoder_features[-1])
        for up, skip in zip(self.ups, reversed(encoder_features[:-1])):
            x = up(x, skip)
        x = self.head(x)
        x = x[..., :height, :width]
        if self.residual:
            x = torch.clamp(input_tensor + x, 0.0, 1.0)
        else:
            x = torch.sigmoid(x)
        return x

    def architecture_config(self) -> dict:
        return {
            "in_channels": 3,
            "out_channels": 3,
            "base_channels": self.base_channels,
            "depth": self.depth,
            "dropout": self.dropout,
            "residual": self.residual,
        }


def build_compact_unet(config: dict) -> CompactUNet:
    return CompactUNet(
        in_channels=int(config.get("in_channels", 3)),
        out_channels=int(config.get("out_channels", 3)),
        base_channels=int(config.get("base_channels", 32)),
        depth=int(config.get("depth", 3)),
        dropout=float(config.get("dropout", 0.0)),
        residual=bool(config.get("residual", True)),
    )
