"""Train, resume or evaluate a CTBR pilot using depth, attitude and command history."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
import yaml

from .approach import train_approaches
from .cnn_mlp import CNNPilot
from .physics import GRAVITY, HZ
from .rollout import Simulator, WindowRunner, evaluate, windows
from .scene import ROOT, make_tracks


def load_config(training, flight=None):
    config = yaml.safe_load(Path(training).read_text())
    if flight:
        game = yaml.safe_load(Path(flight).read_text())
        config["flight"] = {key: game[key] for key in ("dynamics", "camera", "random")}
    return config


def validate(config):
    t, p, flight = config["train"], config["policy"], config["flight"]
    d, course = flight["dynamics"], flight["random"]
    for name in (
        "batch",
        "iterations",
        "save_every",
        "eval_steps",
        "rollout",
        "window",
        "stride",
        "approach_steps",
        "speed_steps",
    ):
        if type(t.get(name)) is not int or t[name] <= 0:
            raise ValueError(f"train.{name} must be a positive integer")
    windows(t["rollout"], t["window"], t["stride"])
    if not (0 <= t["flying_fraction"] <= 1 and 0 < t["batch"] <= 65535):
        raise ValueError("Invalid batch size or fraction of airborne starts")
    if not (0 < t["lr"] and 0 < t["grad_clip"]):
        raise ValueError("Learning rate and clip norm must be positive")
    if t["physics_hz"] != HZ or p["type"] != "cnn_mlp":
        raise ValueError("The curriculum requires a 60 Hz CNN+MLP policy")
    if (p["width"], p["height"], p["samples_per_axis"]) != (32, 18, 2):
        raise ValueError("Expected 32x18 depth with 2x2 sampling")
    dims = [p["feature_dim"], *p["hidden"]]
    if len(dims) != 3 or any(type(x) is not int or x <= 0 for x in dims):
        raise ValueError("Expected positive feature width and two hidden layer widths")
    if not 0 < p["max_rate"] <= 12:
        raise ValueError("Invalid rate limit")
    speeds = p.get("speed_range")
    if (
        not isinstance(speeds, list)
        or len(speeds) != 2
        or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in speeds)
        or not 0 < speeds[0] <= 4
        or speeds[1] < 10
        or p.get("reference_speed") != 10
    ):
        raise ValueError("Expected speed range covering 4–10 m/s and reference speed 10 m/s")
    if not (
        0 < d["mass"] * GRAVITY < d["thrust_max"]
        and d["tau_rate"] > 0
        and d["tau_thrust"] > 0
        and 0 <= d["linear_drag"] <= 10
    ):
        raise ValueError("Invalid CTBR parameters")
    if len(d["radii"]) != 3 or min(d["radii"]) <= 0 or len(d["wind"]) != 3:
        raise ValueError("Expected 3 positive radii and a 3D wind vector")
    if not (5 <= course["spacing"] <= 60 and 0 <= course["lateral"] <= 0.8 * course["spacing"]):
        raise ValueError("Invalid endless course spacing or lateral displacement")
    if not 0 < flight["camera"]["fov"] < 180:
        raise ValueError("Invalid horizontal field of view")


def tracks(config, device, iteration=None):
    """Reproducible per-iteration seeds, reserving the upper half for validation."""
    t = config["train"]
    validation = iteration is None
    start = t["seed"] + (0 if validation else iteration * t["batch"])
    offset = 2**31 if validation else 0
    seeds = [offset + (start + j) % 2**31 for j in range(t["batch"])]
    steps = t["eval_steps"] if validation else t["rollout"]
    return make_tracks(seeds, steps, config["flight"], device)


def scalars(metrics):
    values = torch.stack([v.float() for v in metrics.values()]).tolist()
    if not all(math.isfinite(x) for x in values):
        raise FloatingPointError("Nonfinite training metric")
    return dict(zip(metrics, values))


def checkpoint(path, config, policy, optimizer, iteration, validation):
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "config": config,
            "iteration": iteration,
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "validation": validation,
        },
        temp,
    )
    temp.replace(path)


def run(args):
    saved = None
    if args.target_speed is not None and not args.eval:
        raise ValueError("--target-speed requires --eval")
    if args.resume or args.eval:
        if args.config or args.flight:
            raise ValueError("Resume/evaluation uses the checkpoint configuration")
        saved = torch.load(args.resume or args.eval, map_location="cpu", weights_only=True)
        config = saved["config"]
        # The original speed60-turn training snapshot predates the deployment default.
        config["policy"].setdefault("reference_speed", 10.0)
    else:
        config = load_config(args.config or ROOT / "config/train.yaml", args.flight)
    t = config["train"]
    for name in ("iterations", "batch", "seed", "save_every", "eval_steps"):
        if getattr(args, name) is not None:
            t[name] = getattr(args, name)
    if args.eager:
        t["cuda_graph"] = False
    validate(config)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires PyTorch with CUDA and an NVIDIA GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(t["seed"])
    policy = CNNPilot(config["policy"], config["flight"]["dynamics"]).to(device)
    sim = Simulator(config, device)
    validation_tracks = tracks(config, device)
    if saved:
        policy.load_state_dict(saved["model"])
    low, high = config["policy"]["speed_range"]
    if args.eval:
        target = sim.reference_speed if args.target_speed is None else args.target_speed
        if not low <= target <= high:
            raise ValueError("Requested speed is outside the trained range")
        validation_speed = validation_tracks.new_full((t["batch"],), target)
        metrics = evaluate(sim, policy.eval(), validation_tracks, t["eval_steps"], validation_speed)
        print(
            json.dumps(
                dict(
                    iteration=saved["iteration"],
                    steps=t["eval_steps"],
                    physics_hz=t["physics_hz"],
                    batch=t["batch"],
                    seed=t["seed"],
                    target_speed=target,
                    **scalars(metrics),
                )
            )
        )
        return

    # Select checkpoints across the complete command range, including slow turns.
    validation_speed = torch.linspace(low, high, t["batch"], device=device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=t["lr"], weight_decay=1e-4)
    start = 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["iteration"]
    if start >= t["iterations"]:
        raise ValueError("--iterations must exceed the completed iteration count")
    directory = args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if not saved:
        train_approaches(policy, sim, config, device)
        train_approaches(policy, sim, config, device, vary_speed=True)
    runner = WindowRunner(sim, policy, t, tracks(config, device, start))
    print(
        f"{directory.resolve()} | control {HZ} Hz, physics {t['physics_hz']} Hz | "
        f"{len(runner.ranges)} windows | {sum(p.numel() for p in policy.parameters())} parameters",
        flush=True,
    )
    best = None
    with (directory / "metrics.jsonl").open("w") as log:
        for i in range(start, t["iterations"]):
            iteration = i + 1
            started = perf_counter()
            generator = torch.Generator(device=device).manual_seed(t["seed"] + i)
            speeds = torch.empty(t["batch"], device=device).uniform_(low, high, generator=generator)
            data = runner.backward(tracks(config, device, i), speeds)
            data.update(target_min=speeds.min(), target_max=speeds.max(), target_mean=speeds.mean())
            data["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), t["grad_clip"], error_if_nonfinite=True
            )
            row = dict(iteration=iteration, **scalars(data))
            optimizer.step()
            torch.cuda.synchronize(device)
            row["train_ms"] = 1000 * (perf_counter() - started)
            if iteration % t["save_every"] == 0 or iteration == t["iterations"]:
                validation = scalars(
                    evaluate(sim, policy, validation_tracks, t["eval_steps"], validation_speed)
                )
                row["validation"] = validation
                checkpoint(directory / "last.pt", config, policy, optimizer, iteration, validation)
                quality = validation["survival"] - validation["speed_mae"] / high
                rank = (quality, validation["gates"], -validation["max_abs_y"])
                if best is None or rank > best:
                    best = rank
                    checkpoint(
                        directory / "best.pt", config, policy, optimizer, iteration, validation
                    )
                    torch.jit.script(policy).save(str(directory / "pilot.ts"))
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if i == start or iteration % 10 == 0 or "validation" in row:
                print(
                    f"{iteration:5d} loss={row['loss']:.4f} gates={row['gates']:.2f} "
                    f"contact={row['contact']:.1%} missed={row['miss']:.1%} "
                    f"grad={row['grad_norm']:.3f}",
                    row.get("validation", ""),
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-speed", type=float, help="Evaluation command (default 10 m/s)")
    parser.add_argument("--config", type=Path, help="Training YAML")
    parser.add_argument(
        "--flight",
        type=Path,
        help="Override the training camera, dynamics and gates with game YAML",
    )
    parser.add_argument("--output", type=Path, help="New run directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--eval", type=Path)
    parser.add_argument(
        "--eager", action="store_true", help="Disable CUDA Graph replay for debugging"
    )
    parser.add_argument(
        "--iterations", type=int, help="Total training iterations, including resumed ones"
    )
    for name in ("batch", "seed", "save-every", "eval-steps"):
        parser.add_argument("--" + name, type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
