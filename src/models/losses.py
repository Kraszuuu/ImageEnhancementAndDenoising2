"""Loss functions: L1 plus pretrained VGG perceptual loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        from torchvision.models import VGG16_Weights

        vgg_features = torchvision.models.vgg16(
            weights=VGG16_Weights.IMAGENET1K_V1
        ).features
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(*list(vgg_features[:4])),
                nn.Sequential(*list(vgg_features[4:9])),
                nn.Sequential(*list(vgg_features[9:16])),
            ]
        )
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.blocks.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        for block in self.blocks:
            block.eval()
        return self

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.clamp(pred, 0.0, 1.0)
        target = torch.clamp(target, 0.0, 1.0)
        pred_features = (pred - self.mean) / self.std
        target_features = (target - self.mean) / self.std
        losses = []
        for block in self.blocks:
            pred_features = block(pred_features)
            target_features = block(target_features)
            losses.append(F.l1_loss(pred_features, target_features))
        return torch.stack(losses).mean()


class CombinedLoss(nn.Module):
    def __init__(self, lambda_perceptual: float = 0.05):
        super().__init__()
        self.lambda_perceptual = float(lambda_perceptual)
        self.l1 = nn.L1Loss()
        self.perceptual = None if self.lambda_perceptual <= 0.0 else VGGPerceptualLoss()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.train(False)
        return self

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        l1_value = self.l1(pred, target)
        if self.perceptual is None:
            zero = l1_value.new_tensor(0.0)
            return l1_value, {"l1": l1_value.detach(), "perceptual": zero.detach()}
        perceptual_value = self.perceptual(pred, target)
        total = l1_value + self.lambda_perceptual * perceptual_value
        return total, {
            "l1": l1_value.detach(),
            "perceptual": perceptual_value.detach(),
        }
