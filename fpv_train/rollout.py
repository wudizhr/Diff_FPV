"""Closed-loop simulation and overlapping truncated backpropagation."""

from typing import NamedTuple

import torch
from torch import Tensor

from .loss import GateLoss
from .physics import GRAVITY, Dynamics, State, turn_scale
from .scene import LAST_START_GATE, Scene


def windows(steps, length, stride):
    """Return [start,end) ranges and the number of steps already counted in the loss."""
    if not (0 < stride <= length <= steps) or (steps - length) % stride:
        raise ValueError("Require 0 < stride <= window <= rollout and exact coverage")
    return [
        (i, i + length, length - stride if i else 0) for i in range(0, steps - length + 1, stride)
    ]


class Transition(NamedTuple):
    p: Tensor
    v: Tensor
    up: Tensor
    delta: Tensor
    goal: Tensor
    forward: Tensor
    alive: Tensor


class Simulator:
    def __init__(self, config, device):
        flight = config["flight"]
        self.dynamics = Dynamics(flight["dynamics"], device)
        self.scene = Scene(flight, config["policy"], device)
        self.loss = GateLoss(config["loss"], flight, device)
        self.reference_speed = config["policy"]["reference_speed"]
        self.height = flight["random"]["height"] / 2 + 0.5
        self.flying_fraction = config["train"]["flying_fraction"]

    def reset(self, batch):
        return self.dynamics.reset(batch, self.height)

    def training_start(self, tracks, target_speed):
        """Mix pad releases with rolling starts across the course."""
        state = self.reset(len(tracks))
        n = int(len(tracks) * self.flying_fraction)
        if not n:
            return state
        # reset() shares zero tensors, so allocate independent writable fields.
        state = State(*(x.clone() for x in state))
        self.start_in_turn(state, tracks[:n], target_speed)
        return state

    def start_in_turn(self, state, tracks, target_speed):
        """Start just after different gates with the previous turn's lateral motion."""
        n = len(tracks)
        rows = torch.arange(n, device=tracks.device)
        index = 1 + rows % (LAST_START_GATE - 1)
        gate = tracks[rows, index, :3]
        previous = tracks[rows, index - 1, :3]
        vy = (0.55 * (gate[:, 1] - previous[:, 1])).clamp(-2.0, 2.0)
        state.p[:n] = gate
        state.p[:n, 0] += 0.6
        state.p[:n, 1] += 0.15 * vy
        state.p[:n, 2] = self.height
        state.target[:n] = index.int() + 1
        speed = target_speed[:n]
        pitch = torch.atan(self.dynamics.drag * speed / GRAVITY)
        c, s = pitch.cos(), pitch.sin()
        state.v[:n, 0] = speed
        state.v[:n, 1] = vy
        heading = (vy / (turn_scale(speed) * c)).clamp(-1, 1).asin()
        cy, sy = heading.cos(), heading.sin()
        state.R[:n, 0, 0] = c * cy
        state.R[:n, 0, 1] = -sy
        state.R[:n, 0, 2] = s * cy
        state.R[:n, 1, 0] = c * sy
        state.R[:n, 1, 1] = cy
        state.R[:n, 1, 2] = s * sy
        state.R[:n, 2, 0] = -s
        state.R[:n, 2, 2] = c
        thrust = self.dynamics.hover / c[:, None]
        state.history[:n, :, 0] = thrust
        state.thrust[:n] = thrust

    def step(self, policy, state, tracks, target_speed):
        gates, index = self.scene.visible(tracks, state.target)
        depth = self.scene.depth(state, gates)
        action = policy(state.R, state.history, depth, target_speed)
        updated = self.dynamics.step(state, action)
        event = self.scene.events(state, updated, gates, index)
        alive = state.status == 0
        # The terminal transition contributes to loss. Later states are masked;
        # no automatic respawn or extra credit after a collision/missed gate.
        passed = (alive & (event == 1)).int()
        status = torch.where(alive, event.clamp_max(0), state.status)
        # Freeze terminated environments at the last valid pose. In particular
        # never cast rays from below the ground after a crash.
        keep = status == 0
        fields = [
            torch.where(keep.view(-1, *([1] * (x.ndim - 1))), x, old)
            for x, old in zip(updated[:-2], state[:-2])
        ]
        new_state = State(*fields, state.target + passed, status)
        goal = gates.gather(1, index.long()[:, None, None].expand(-1, 1, 5)).squeeze(1)
        row = Transition(
            updated.p,
            updated.v,
            updated.R[:, 2, 2],
            action - state.history[:, -1],
            goal,
            updated.R[:, :2, 0],
            alive,
        )
        return new_state, row

    def window(self, policy, state, tracks, stride, owned, target_speed):
        """Replay from a detached boundary, not from the previous window's end."""
        rows = []
        for t in range(len(owned)):
            state, row = self.step(policy, state, tracks, target_speed)
            rows.append(row)
            if t + 1 == stride:
                restart = state.detached()
        data = Transition(*(torch.stack(values) for values in zip(*rows)))
        terms = self.loss(*data[:-1], target_speed=target_speed)
        # The overlap is context for BPTT. Its scalar losses have already been
        # counted in the preceding window, but its gradients remain connected.
        valid = data.alive & owned[:, None]
        sums = (terms * valid[..., None]).sum(dim=(0, 1))
        objective = (sums * self.loss.weights).sum()
        gradients = torch.autograd.grad(objective, tuple(policy.parameters()))
        stats = torch.cat((sums.detach(), valid.sum().reshape(1)))
        return restart, state.detached(), stats, gradients


class WindowRunner:
    """Eager and CUDA Graph execution share exactly the same window function.

    A single fixed-shape graph replays on different states and tracks. Only one
    window of autograd buffers is retained. Outputs are consumed before replay.
    """

    def __init__(self, simulator, policy, cfg, sample_tracks):
        self.sim, self.policy = simulator, policy
        self.stride = cfg["stride"]
        self.ranges = windows(cfg["rollout"], cfg["window"], self.stride)
        self.time = torch.arange(cfg["window"], device=sample_tracks.device)
        # Replay reads this same buffer across every overlapping window.
        self.target_speed = sample_tracks.new_full((len(sample_tracks),), simulator.reference_speed)
        self.graph = None
        if cfg["cuda_graph"]:
            self._capture(sample_tracks)

    def _capture(self, tracks):
        self.inputs = State(*(x.clone() for x in self.sim.reset(len(tracks))))
        self.tracks = tracks.clone()
        self.owned = self.time >= 0
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._window(self.inputs, self.tracks, self.owned)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self._window(self.inputs, self.tracks, self.owned)

    def _window(self, state, tracks, owned):
        return self.sim.window(self.policy, state, tracks, self.stride, owned, self.target_speed)

    def backward(self, tracks, target_speed):
        if target_speed.shape != self.target_speed.shape:
            raise ValueError("Expected one target speed per rollout")
        self.target_speed.copy_(target_speed)
        if self.graph is not None:
            self.tracks.copy_(tracks)
        start = self.sim.training_start(tracks, self.target_speed)
        initial_target = start.target
        total = 0
        params = list(self.policy.parameters())
        for p in params:
            p.grad = torch.zeros_like(p)
        for _, _, skip in self.ranges:
            owned = self.time >= skip
            if self.graph is None:
                result = self._window(start, tracks, owned)
            else:
                for dst, src in zip(self.inputs, start):
                    dst.copy_(src)
                self.owned.copy_(owned)
                self.graph.replay()
                result = self.outputs
            start, final, stats, gradients = result
            total = total + stats
            for p, grad in zip(params, gradients):
                p.grad.add_(grad)
        # Accumulate with frozen parameters over the entire 300-step trajectory.
        count = total[-1].clamp_min(1)
        for p in params:
            p.grad.div_(count)
        means = total[:-1] / count
        metrics = dict(zip(self.sim.loss.names, means))
        metrics.update(loss=(means * self.sim.loss.weights).sum(), live_steps=count / len(tracks))
        return {**metrics, **outcomes(final._replace(target=final.target - initial_target))}


def outcomes(state):
    return {
        "gates": state.target.float().mean(),
        "max_gates": state.target.max(),
        "contact": (state.status == -1).float().mean(),
        "miss": (state.status == -2).float().mean(),
        "survival": (state.status == 0).float().mean(),
    }


@torch.no_grad()
def evaluate(sim, policy, tracks, steps, target_speed):
    state = sim.reset(len(tracks))
    # Compare pilots even when all of them finish the same number of gates.
    total = state.p.new_zeros(len(tracks))
    worst = torch.zeros_like(total)
    speed_sum = error_sum = active = total.new_zeros(())
    for _ in range(steps):
        before = state
        state, row = sim.step(policy, state, tracks, target_speed)
        speed_sum = speed_sum + (row.v[:, 0] * row.alive).sum()
        error_sum = error_sum + ((row.v[:, 0] - target_speed).abs() * row.alive).sum()
        active = active + row.alive.sum()
        passed = state.target > before.target
        # Interpolate to the gate plane, then measure offset in gate coordinates.
        normal = row.goal[:, 3:5]
        offset = before.p[:, :2] - row.goal[:, :2]
        travel = state.p[:, :2] - before.p[:, :2]
        t = -(offset * normal).sum(1) / (travel * normal).sum(1).clamp_min(1e-8)
        hit = offset + t.clamp(0, 1)[:, None] * travel
        y = hit[:, 1] * normal[:, 0] - hit[:, 0] * normal[:, 1]
        error = torch.where(passed, y.abs(), 0.0)
        total += error
        worst = torch.maximum(worst, error)
    result = {
        **outcomes(state),
        "min_gates": state.target.min(),
        "mean_abs_y": total.sum() / state.target.sum().clamp_min(1),
        "max_abs_y": worst.max(),
    }
    result.update(vx=speed_sum / active.clamp_min(1), speed_mae=error_sum / active.clamp_min(1))
    return result
