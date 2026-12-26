"""Endless tracks, depth rays and discrete events. No gradients through visibility."""

import ctypes as ct
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
VISIBLE = 16
BEHIND = 3
LAST_START_GATE = 7  # one-based, for starts just beyond a gate


def course(seed, count, cfg):
    """Match std::mt19937 in Endless::begin/append, including its draw order."""
    rng = np.random.RandomState(seed)
    noise = rng.randint(0, 2**32, size=2 * count - 1, dtype=np.uint32)
    noise = noise.astype(np.float64) * (2.0 / (2**32 - 1)) - 1.0
    dy = noise[::2] * cfg["lateral"]
    xyz = np.zeros((count, 3))
    xyz[:, 0] = 6.4 + np.arange(count) * cfg["spacing"]
    xyz[1:, 1] = dy[:-1].cumsum()
    xyz[:, 2] = cfg["height"] / 2 + 0.5
    xyz[1:, 2] += 0.35 * noise[1::2]
    yaw = np.zeros(count)
    yaw[1:] = np.arctan2(dy[:-1] + dy[1:], 2 * cfg["spacing"])
    return np.column_stack((xyz, np.cos(yaw), np.sin(yaw))).astype(np.float32)


def make_tracks(seeds, steps, flight, device):
    """At most one new gate per control tick, including rolling starts."""
    cfg = flight["random"]
    count = VISIBLE + LAST_START_GATE + steps
    data = np.stack([course(int(seed), count, cfg) for seed in seeds])
    return torch.from_numpy(data).to(device)


def camera_rays(camera, policy):
    """Unnormalized body-frame pinhole rays. Z depth is along the optical axis."""
    h, w, n = policy["height"], policy["width"], policy["samples_per_axis"]
    focal = w * n / (2 * math.tan(math.radians(camera["fov"]) / 2))
    y, x = torch.meshgrid(torch.arange(h * n), torch.arange(w * n), indexing="ij")
    right = (x + 0.5 - w * n / 2) / focal
    up = (h * n / 2 - y - 0.5) / focal
    tilt = math.radians(camera["tilt"])
    c, s = math.cos(tilt), math.sin(tilt)
    rays = torch.stack((c - s * up, -right, s + c * up), dim=-1)
    return rays.reshape(h, n, w, n, 3).transpose(1, 2).reshape(h, w, n * n, 3).contiguous()


class Scene:
    """Thin CUDA interface. All tensors remain on the current torch stream."""

    def __init__(self, flight, policy, device):
        self.device = device
        self.rays = camera_rays(flight["camera"], policy).to(device=device, dtype=torch.float32)
        self.offset = torch.arange(VISIBLE, device=device)
        self.radii = flight["dynamics"]["radii"]
        gates = flight["random"]
        self.half_size = (gates["width"] / 2, gates["height"] / 2)
        self.lib = ct.CDLL(str(ROOT / "build/libfpv_batch.so"))
        ptr, integer, real = ct.c_void_p, ct.c_int, ct.c_float
        self.lib.render_depth.argtypes = [ptr] * 4 + [integer] * 3 + [real] * 2 + [ptr] * 2
        self.lib.classify_step.argtypes = [ptr] * 6 + [integer] + [real] * 5 + [ptr] * 2

    def ptr(self, tensor, shape, dtype=torch.float32):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.device != self.device
        ):
            raise ValueError(f"Expected contiguous {dtype} {shape} on {self.device}")
        return tensor.data_ptr()

    def visible(self, tracks, target):
        # Keeping global doubles on the host is unnecessary for a finite rollout.
        start = (target - BEHIND).clamp_min(0)
        indices = start[:, None] + self.offset
        gates = tracks.gather(1, indices[..., None].expand(-1, -1, 5))
        return gates, target - start

    @torch.no_grad()
    def depth(self, state, gates):
        batch = len(state.p)
        h, w, samples, _ = self.rays.shape
        out = state.p.new_empty((batch, h, w))
        error = self.lib.render_depth(
            self.ptr(state.p, (batch, 3)),
            self.ptr(state.R, (batch, 3, 3)),
            self.ptr(gates, (batch, VISIBLE, 5)),
            self.rays.data_ptr(),
            batch,
            h * w,
            samples,
            *self.half_size,
            out.data_ptr(),
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if error:
            raise RuntimeError(f"CUDA depth kernel failed: {error}")
        return out

    @torch.no_grad()
    def events(self, start, end, gates, index):
        batch = len(start.p)
        out = torch.empty_like(index)
        error = self.lib.classify_step(
            self.ptr(start.p, (batch, 3)),
            self.ptr(start.R, (batch, 3, 3)),
            self.ptr(end.p, (batch, 3)),
            self.ptr(end.R, (batch, 3, 3)),
            self.ptr(gates, (batch, VISIBLE, 5)),
            self.ptr(index, (batch,), torch.int32),
            batch,
            *self.radii,
            *self.half_size,
            out.data_ptr(),
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if error:
            raise RuntimeError(f"CUDA contact kernel failed: {error}")
        return out
