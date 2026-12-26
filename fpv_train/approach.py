"""Two stages of nine-step differentiable gate approaches without action labels."""

import torch

from .physics import GRAVITY, TURN_SCALE, rotation_matrix, turn_scale
from .scene import VISIBLE, make_tracks


def approach_loss(policy, sim, tracks, spacing, batch=384, speed_range=None):
    """Start in flight before the second gate. Score nine physical transitions."""
    device = tracks.device

    def noise():
        return 2 * torch.rand(batch, device=device) - 1

    gates = tracks[torch.randint(len(tracks), (batch,), device=device)]
    goal = gates[:, 1, :3]
    state = sim.reset(batch)
    # A 20 m/s approach travels 3 m in nine ticks. Leave clearance
    # before the target, while retaining the original 5 m/s sampler.
    speed = None
    distance = 2 + spacing / 2 * (1 + noise())
    if speed_range is not None:
        speed = torch.empty(batch, device=device).uniform_(*speed_range)
        distance = torch.maximum(distance, speed * 0.15 + 0.6)
    blend = ((distance - 2) / (spacing - 3)).clamp(0, 1)
    offset = (goal[:, 1] - gates[:, 0, 1]) * blend + noise() * 0.45
    state.p[:, 0] = goal[:, 0] - distance
    state.p[:, 1] = goal[:, 1] - offset
    state.p[:, 2] += 0.5 * noise()
    roll, pitch, yaw = noise() * 0.48, 0.13 + noise() * 0.22, noise() * 0.42
    if speed is None:
        speed = torch.full_like(roll, 5.0)
    else:
        pitch = pitch - 0.13 + torch.atan(speed * sim.dynamics.drag / GRAVITY)
    vary_speed = speed_range is not None
    if vary_speed:
        # Cover banks and headings encountered in faster turns.
        roll = roll * 1.45
    rotation = rotation_matrix(roll, pitch, yaw)
    scale = turn_scale(speed) if vary_speed else TURN_SCALE
    vy = rotation[:, 1, 0] * scale if vary_speed else yaw.sin() * scale
    velocity = torch.stack((speed, vy, noise() * 0.15), 1)
    history = state.history + 0.6 * torch.randn_like(state.history)
    history = history + 0.6 * torch.randn_like(state.history[:, :1])
    state = state._replace(R=rotation, v=velocity, history=history)

    # These approaches end before the target plane. Recompute the observation
    # and control at every tick. Noise affects only the observed command history.
    # Shorter lookahead for turns at higher commanded speeds.
    horizon = (5.5 / speed).clamp(0.5, 0.8) if vary_speed else 0.8
    losses = []
    for _ in range(9):
        depth = sim.scene.depth(state, gates)
        observed = state.history + 0.65 * torch.randn_like(state.history)
        action = policy(state.R, observed, depth, speed)
        state = sim.dynamics.step(state, action)

        # Penalize predicted drift, including the effect of the new acceleration.
        # All terms use the simulated state. There is no target action or teacher.
        p, v, a = state.p, state.v, state.a
        speed_error = v[:, 0] + 0.5 * a[:, 0] - speed
        lateral = p[:, 1] + horizon * v[:, 1] + 0.5 * horizon**2 * a[:, 1] - goal[:, 1]
        height = p[:, 2] + v[:, 2] + 0.55 * a[:, 2] - sim.height
        slip = state.R[:, 1, 0] * scale - v[:, 1]
        cost = (
            speed_error.square()
            + lateral.square()
            + 1.5 * height.square()
            + 8 * slip.square()
            + 0.12 * state.omega.square().sum(1)
        )
        if vary_speed:
            cost = cost + 2.0 * state.R[:, 1, 0].square()
        losses.append(cost.mean())
    return torch.stack(losses).mean()


def train_approaches(policy, sim, config, device, *, vary_speed=False):
    train = config["train"]
    steps = train["speed_steps" if vary_speed else "approach_steps"]
    speed_range = config["policy"]["speed_range"] if vary_speed else None
    flight = config["flight"]
    seeds = [(train["seed"] + i) % 2**31 for i in range(4096)]
    tracks = make_tracks(seeds, 1, flight, device)[:, :VISIBLE].contiguous()
    params = tuple(policy.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.00035 if vary_speed else 0.0006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.000015 if vary_speed else 0.00005
    )

    def backward():
        loss = approach_loss(
            policy, sim, tracks, flight["random"]["spacing"], speed_range=speed_range
        )
        return loss, torch.autograd.grad(loss, params)

    graph = None
    if train["cuda_graph"]:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            loss, grads = backward()

    for i in range(1, steps + 1):
        if graph is None:
            loss, grads = backward()
        else:
            graph.replay()
        for param, grad in zip(params, grads):
            param.grad = grad
        optimizer.step()
        schedule.step()
        if i % 500 == 0 or i == steps:
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite approach loss")
            phase = "Random speed" if vary_speed else "Physics"
            print(f"{phase} approaches {i}/{steps} loss={loss.item():.5f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
