"""Paired speed tracking tests for the exported game policy."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from .physics import HZ
from .rollout import Simulator
from .scene import ROOT
from .train import tracks, validate


@torch.no_grad()
def sweep(sim, policy, courses, speeds, seconds, settle, *, sequence=False):
    """Replay the same tracks for each command, or switch commands without resetting."""
    copies = 1 if sequence else len(speeds)
    batch = len(courses)
    courses = courses.repeat(copies, 1, 1)
    state = sim.reset(len(courses))
    results = []
    segments = [[s] for s in speeds] if sequence else [speeds]
    for commands in segments:
        targets = courses.new_tensor(commands).repeat_interleave(batch)
        start = state.target
        entered = state.status == 0
        vx_sum = torch.zeros_like(targets)
        error_sum = torch.zeros_like(targets)
        count = torch.zeros_like(targets)
        duration = torch.zeros_like(targets)
        reverse_ticks = torch.zeros_like(targets)
        for tick in range(seconds * HZ):
            state, row = sim.step(policy, state, courses, targets)
            duration += row.alive
            reverse_ticks += row.alive & (row.v[:, 0] < -0.5)
            if tick >= settle * HZ:
                vx_sum += row.v[:, 0] * row.alive
                error_sum += (row.v[:, 0] - targets).abs() * row.alive
                count += row.alive
            if (tick + 1) % HZ == 0 and not (state.status == 0).any():
                break

        for i, target in enumerate(commands):
            sl = slice(i * batch, (i + 1) * batch)
            status = state.status[sl]
            ran = entered[sl]
            valid = count[sl].sum().item()
            gates = (state.target[sl] - start[sl]).float()
            # A flyer circling away from the course is not a tracking success.
            reversed_flight = reverse_ticks[sl] >= HZ
            tracking = (
                (status == 0)
                & (gates > 0)
                & ~reversed_flight
                & (error_sum[sl] <= 0.1 * target * count[sl])
            )
            metrics = {
                "tracked": int(tracking.sum()),
                "reversed": int(reversed_flight.sum()),
                "target": target,
                "starts": int(ran.sum()),
                "survived": int((status == 0).sum()),
                "contact": int(((status == -1) & ran).sum()),
                "miss": int(((status == -2) & ran).sum()),
                "gates": gates[ran].mean().item() if ran.any() else None,
                "duration_s": duration[sl][ran].mean().item() / HZ if ran.any() else None,
                "measured": int((count[sl] > 0).sum()),
                "vx": vx_sum[sl].sum().item() / valid if valid else None,
                "mae": error_sum[sl].sum().item() / valid if valid else None,
            }
            results.append(metrics)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "policy",
        nargs="?",
        type=Path,
        default=ROOT / "models/main/pilot.ts",
        help="Trusted pilot.ts with adjacent config.yaml",
    )
    parser.add_argument(
        "--speeds", nargs="+", type=float, help="Speed commands in m/s (default 10)"
    )
    parser.add_argument("--seconds", type=int, default=30, help="Seconds per command")
    parser.add_argument(
        "--settle", type=int, default=10, help="Skip these seconds only for speed metrics"
    )
    parser.add_argument(
        "--sequence", action="store_true", help="Change speed in flight without resets"
    )
    parser.add_argument(
        "--batch", type=int, default=128, help="Number of paired random courses per speed"
    )
    parser.add_argument("--seed", type=int, default=3826191)
    parser.add_argument(
        "--straight", action="store_true", help="Remove lateral turns for diagnosis"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.policy.with_name("config.yaml").read_text())
    if not 0 <= args.settle < args.seconds:
        parser.error("Require 0 <= settle < seconds")
    reference = cfg["policy"].setdefault("reference_speed", 10.0)
    if args.speeds is None:
        args.speeds = [reference]
    low, high = cfg["policy"]["speed_range"]
    if not all(low <= speed <= high for speed in args.speeds):
        parser.error(f"Expected speeds in [{low}, {high}]")
    if args.batch * (1 if args.sequence else len(args.speeds)) > 65535:
        parser.error("Reduce the course count or number of speeds")
    intervals = len(args.speeds) if args.sequence else 1
    cfg["train"].update(seed=args.seed, batch=args.batch, eval_steps=args.seconds * HZ * intervals)
    if args.straight:
        cfg["flight"]["random"]["lateral"] = 0
    validate(cfg)
    device = torch.device("cuda", torch.cuda.current_device())
    sim = Simulator(cfg, device)
    net = torch.jit.load(str(args.policy), map_location=device).eval()
    results = sweep(
        sim,
        net,
        tracks(cfg, device),
        args.speeds,
        args.seconds,
        args.settle,
        sequence=args.sequence,
    )
    report = {
        "policy": str(
            args.policy.relative_to(ROOT) if args.policy.is_relative_to(ROOT) else args.policy
        ),
        "seed": args.seed,
        "batch": args.batch,
        "seconds": args.seconds,
        "settle": args.settle,
        "sequence": args.sequence,
        "straight": args.straight,
        "results": results,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in results:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
