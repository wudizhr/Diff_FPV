"""Differentiable batched version of src/sim.cpp::Body (UniGapNav CTBR).

All vectors use forward/left/up. Rotation columns are body axes in world
coordinates. A leading batch dimension is implicit throughout this module.
"""

from typing import NamedTuple

import torch
from torch import Tensor

HZ = 60
GRAVITY = 9.80665
HISTORY = 5
TURN_SCALE = 7.0  # lateral speed per radian of heading for synthetic turning states


def turn_scale(speed):
    """Allow a smaller heading change per unit of lateral speed at high cruise speeds."""
    return (speed * 0.8 + 3).clamp_min(TURN_SCALE)


class State(NamedTuple):
    p: Tensor
    v: Tensor
    a: Tensor
    R: Tensor
    omega: Tensor
    thrust: Tensor
    history: Tensor  # [B, 5, 4] oldest to newest; physical units N, rad/s
    target: Tensor  # number of gates passed, also the next gate's index
    status: Tensor  # 0 alive, -1 contact, -2 missed opening

    def detached(self):
        return State(*(x.detach() for x in self))


def rotation_matrix(roll, pitch, yaw):
    """Batched body-to-world rotations, Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = roll.cos(), roll.sin()
    cp, sp = pitch.cos(), pitch.sin()
    cy, sy = yaw.cos(), yaw.sin()
    return torch.stack(
        (
            cp * cy,
            cy * sp * sr - sy * cr,
            cy * sp * cr + sy * sr,
            cp * sy,
            sy * sp * sr + cy * cr,
            sy * sp * cr - cy * sr,
            -sp,
            cp * sr,
            cp * cr,
        ),
        dim=1,
    ).reshape(-1, 3, 3)


def rotation_increment(rotvec: Tensor) -> Tensor:
    """SO(3) exponential with a finite derivative at zero angular velocity."""
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    # Per-tick rotations are small. Match the game's Taylor branch
    # without sqrt(0) or cancellation in the float32 backward pass.
    t2 = rotvec.square().sum(-1)[..., None, None]
    a = 1 - t2 / 6 + t2.square() / 120 - t2.pow(3) / 5040
    b = 0.5 - t2 / 24 + t2.square() / 720 - t2.pow(3) / 40320
    identity = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype)
    return identity + a * skew + b * (skew @ skew)


class Dynamics:
    def __init__(self, model, device, dtype=torch.float32):
        self.dt = 1 / HZ
        self.mass = model["mass"]
        self.drag = model["linear_drag"]
        self.hover = GRAVITY * self.mass
        self.wind = torch.tensor(model["wind"], device=device, dtype=dtype)
        self.gravity = torch.tensor([0.0, 0.0, -GRAVITY], device=device, dtype=dtype)
        # A held command has a closed-form first-order response at each tick.
        time = self.gravity.new_tensor(self.dt)
        self.alpha_rate = torch.exp(-time / model["tau_rate"])
        self.alpha_thrust = torch.exp(-time / model["tau_thrust"])

    def reset(self, batch, height):
        """Just released from the virtual pad, level, with a neutral history."""
        pos = self.gravity.new_zeros((batch, 3))
        pos[:, 2] = height
        zero = torch.zeros_like(pos)
        rotation = torch.eye(3, dtype=pos.dtype, device=pos.device).repeat(batch, 1, 1)
        history = pos.new_zeros((batch, HISTORY, 4))
        history[:, :, 0] = self.hover
        index = torch.zeros(batch, dtype=torch.int32, device=pos.device)
        return State(
            pos,
            zero,
            zero,
            rotation,
            zero,
            pos.new_full((batch, 1), self.hover),
            history,
            index,
            index,
        )

    def step(self, state: State, action: Tensor) -> State:
        """Advance one 60 Hz control interval."""
        thrust, rate = action[:, :1], action[:, 1:]
        force = thrust + self.alpha_thrust * (state.thrust - thrust)
        omega = rate + self.alpha_rate * (state.omega - rate)
        dt = self.dt
        rotation = state.R @ rotation_increment(omega * dt)
        a = force / self.mass * rotation[:, :, 2] + self.gravity - self.drag * (state.v - self.wind)
        p = state.p + state.v * dt + 0.5 * state.a * dt**2
        v = state.v + 0.5 * (state.a + a) * dt
        history = torch.cat((state.history[:, 1:], action[:, None]), dim=1)
        return State(p, v, a, rotation, omega, force, history, state.target, state.status)
