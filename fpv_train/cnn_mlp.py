"""Feed-forward CTBR policy with separate depth and body encoders."""

import math

import torch
from torch import Tensor, nn

from .physics import GRAVITY, HISTORY


class CNNPilot(nn.Module):
    """Encode a single image and a fixed five-command history. No hidden state."""

    def __init__(self, policy, model):
        super().__init__()
        dim = policy["feature_dim"]
        h1, h2 = policy["hidden"]
        self.height = int(policy["height"])
        self.width = int(policy["width"])
        self.max_rate = float(policy["max_rate"])
        self.max_thrust = float(model["thrust_max"])
        self.hover = float(model["mass"]) * GRAVITY
        self.hover_logit = math.log(self.hover / (self.max_thrust - self.hover))

        # Same strided convolution stem as UniGapNav's range image encoder.
        self.vision = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(128 * 2 * 4, dim, bias=False),
        )
        self.proprio = nn.Sequential(
            nn.Linear(9 + HISTORY * 4 + 1, dim),
            nn.LeakyReLU(0.05),
            nn.Linear(dim, dim),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * dim, h1),
            nn.LeakyReLU(0.05),
            nn.Linear(h1, h2),
            nn.LeakyReLU(0.05),
            nn.Linear(h2, 4),
        )
        nn.init.normal_(self.head[-1].weight, std=0.002)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        rotation: Tensor,
        history: Tensor,
        depth_m: Tensor,
        target_speed: Tensor,
    ) -> Tensor:
        """[B,3,3], [B,5,4], [B,H,W], [B] -> collective thrust (N) and body rates (rad/s)."""
        batch = rotation.size(0)
        if rotation.shape != (batch, 3, 3) or history.shape != (batch, 5, 4):
            raise ValueError("Expected rotations [B,3,3] and CTBR history [B,5,4]")
        if depth_m.shape != (batch, self.height, self.width):
            raise ValueError("Depth image shape differs from the configured resolution")

        # Normalize each pixel independently. Infinite sky returns map to zero.
        image = 1.0 - depth_m.unsqueeze(1).clamp(0.0, 25.0) / 25.0
        visual = self.vision(image)
        thrust = (history[:, :, :1] - self.hover) / self.max_thrust
        rates = history[:, :, 1:] / self.max_rate
        past = torch.cat((thrust, rates), dim=2).flatten(1)
        if target_speed.shape != (batch,):
            raise ValueError("Expected target speed [B] in m/s")
        # The first curriculum stage uses a zero speed feature at 5 m/s.
        speed = (target_speed[:, None] - 5.0) / 5.0
        features = torch.cat((rotation.flatten(1), past, speed), dim=1)
        body = self.proprio(features)
        raw = self.head(torch.cat((visual, body), dim=1))

        # Fixed output ranges only. No attitude controller or geometric correction.
        collective = self.max_thrust * torch.sigmoid(raw[:, :1] + self.hover_logit)
        omega = self.max_rate * torch.tanh(raw[:, 1:])
        return torch.cat((collective, omega), dim=1)
