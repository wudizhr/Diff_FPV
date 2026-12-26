"""Differentiable costs on simulated states. Gate geometry stays outside the policy."""

import torch
from torch.nn import functional as F

from .physics import turn_scale


class GateLoss:
    names = (
        "alignment",
        "aperture",
        "progress",
        "floor",
        "attitude",
        "smooth",
        "braking",
        "coordination",
    )

    def __init__(self, config, flight, device):
        self.weights = torch.tensor([config[k] for k in self.names], device=device)
        gates = flight["random"]
        # Conservative centre limits for any orientation, plus a 10 cm buffer.
        self.margin = max(flight["dynamics"]["radii"]) + 0.10
        self.safe = (
            torch.tensor([gates["width"] / 2, gates["height"] / 2], device=device) - self.margin
        )
        if self.safe.min().item() <= 0:
            raise ValueError("Opening is too small for the ellipsoid plus clearance")
        self.max_thrust = flight["dynamics"]["thrust_max"]

    def __call__(self, p, v, up, delta, gate, forward, target_speed):
        """Inputs [time, batch, features]. Use the goal selected BEFORE each step."""
        dx, dy, dz = (p - gate[..., :3]).unbind(-1)
        c, s = gate[..., 3:].unbind(-1)
        vx, vy, vz = v.unbind(-1)
        distance = -(dx * c + dy * s)
        offset = torch.stack((-dx * s + dy * c, dz), -1)
        lateral_speed = torch.stack((-vx * s + vy * c, vz), -1)

        # Intercept the opening, not the gate plane. Stop extrapolating at 0.6 s.
        # Detached urgency prevents reducing loss by staying far from the gate.
        remaining = distance.detach().clamp_min(0)
        eta = (remaining / target_speed).clamp_max(0.6)
        miss = (offset + eta[..., None] * lateral_speed) / self.safe
        near = torch.exp(-remaining / 2)
        alignment = (0.25 + 0.75 * near) * (torch.sqrt(1 + miss.square()) - 1).sum(-1)
        violation = F.softplus(miss.abs() - 1, beta=8)
        aperture = near * violation.square().sum(-1)

        # A nonzero target speed provides a gradient even at a stationary reset.
        progress = ((vx - target_speed) / target_speed).square()
        floor = F.relu(self.margin + 0.35 - p[..., 2]).square()
        attitude = (1 - up).clamp_min(0)
        smooth = (delta[..., 0] / self.max_thrust).square() + delta[..., 1:].square().sum(-1)
        braking = near * (vy / 2.5).square()
        slip = forward[..., 1] * turn_scale(target_speed) - vy
        coordination = (slip / 2.5).square() + F.relu(0.65 - forward[..., 0]).square()
        return torch.stack(
            (alignment, aperture, progress, floor, attitude, smooth, braking, coordination), dim=-1
        )
