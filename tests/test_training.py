"""Run with ./train.sh --test so the native kernels and game reference are current."""

import subprocess
import unittest

import numpy as np
import torch

from fpv_train.cnn_mlp import CNNPilot
from fpv_train.physics import HISTORY, HZ, Dynamics
from fpv_train.rollout import Simulator, WindowRunner, evaluate, windows
from fpv_train.scene import ROOT, VISIBLE, course, make_tracks
from fpv_train.train import load_config, validate


def config():
    return load_config(ROOT / "config/train.yaml")


def make_policy(cfg):
    return CNNPilot(cfg["policy"], cfg["flight"]["dynamics"])


class Training(unittest.TestCase):
    def test_window_accounting(self):
        t = config()["train"]
        ranges = windows(t["rollout"], t["window"], t["stride"])
        self.assertEqual(len(ranges), 11)
        self.assertEqual(ranges[-1], (250, 300, 25))
        self.assertEqual([k for a, b, skip in ranges for k in range(a + skip, b)], list(range(300)))
        self.assertEqual((HISTORY, HZ, t["physics_hz"]), (5, 60, 60))
        with self.assertRaises(ValueError):
            windows(300, 50, 30)

    def test_control_history_and_jacobian(self):
        dynamics = Dynamics(config()["flight"]["dynamics"], "cpu", torch.float64)
        state = dynamics.reset(1, 2.0)
        inputs = torch.tensor(
            [[10.0, 0.0, 0.0, 0.0], [12.0, 0.5, -0.7, 1.0]], dtype=torch.float64, requires_grad=True
        )

        def output(commands):
            first = dynamics.step(state, commands[:1])
            second = dynamics.step(first, commands[1:])
            return second.p, second.v, second.R, second.history

        self.assertTrue(torch.autograd.gradcheck(output, (inputs,), atol=1e-7))
        p, _, _, history = output(inputs)
        torch.testing.assert_close(history[0, -2:], inputs)
        self.assertGreater(torch.autograd.grad(p.sum(), inputs)[0][0].abs().sum().item(), 0)

    def test_curriculum_defaults(self):
        cfg = config()
        validate(cfg)
        self.assertEqual(cfg["policy"]["speed_range"], [3.0, 20.0])
        self.assertEqual(cfg["policy"]["reference_speed"], 10.0)
        self.assertEqual(cfg["train"]["approach_steps"], 3000)
        self.assertEqual(cfg["train"]["speed_steps"], 7200)
        self.assertEqual(cfg["train"]["iterations"], 400)
        self.assertNotIn("pretrain_steps", cfg["train"])
        cfg["train"]["physics_hz"] = 240
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_cnn_fuses_full_state_without_memory(self):
        cfg = config()
        self.assertEqual(cfg["policy"]["type"], "cnn_mlp")
        pilot = make_policy(cfg)
        self.assertFalse(
            any(
                isinstance(layer, (torch.nn.RNNBase, torch.nn.RNNCellBase))
                for layer in pilot.modules()
            )
        )
        self.assertFalse(hasattr(pilot, "observe"))
        d = torch.rand(3, 18, 32, requires_grad=True)
        R = torch.eye(3).repeat(3, 1, 1).requires_grad_()
        h = torch.randn(3, 5, 4, requires_grad=True)
        data = {}

        def capture(name):
            def hook(module, inputs, output):
                data[name] = (inputs[0], output)

            return hook

        for name in ("vision", "proprio", "head"):
            getattr(pilot, name).register_forward_hook(capture(name))
        a = pilot(R, h, d, torch.full((3,), 10.0))
        self.assertEqual(data["vision"][0].shape, (3, 1, 18, 32))
        torch.testing.assert_close(data["vision"][0][:, 0], 1 - d / 25)
        self.assertEqual(data["proprio"][0].shape, (3, 30))
        torch.testing.assert_close(data["proprio"][0][:, :9], R.flatten(1))
        self.assertEqual(data["vision"][1].shape, (3, 192))
        self.assertEqual(data["proprio"][1].shape, (3, 192))
        torch.testing.assert_close(
            data["head"][0], torch.cat([data["vision"][1], data["proprio"][1]], 1)
        )
        self.assertEqual(data["head"][1].shape, (3, 4))
        for grad in torch.autograd.grad(a.sum(), (R, h, d)):
            self.assertTrue(grad.isfinite().all())
            self.assertTrue((grad.abs().sum(0) > 0).all())

    def test_direct_output_no_controller_bypass(self):
        cfg = config()
        p = make_policy(cfg)
        with torch.no_grad():
            p.head[-1].weight.zero_()
            p.head[-1].bias.zero_()
            action = p(
                torch.randn(4, 3, 3),
                torch.randn(4, 5, 4),
                torch.rand(4, 18, 32),
                torch.full((4,), 10.0),
            )
        torch.testing.assert_close(
            action, torch.tensor([[p.hover, 0.0, 0.0, 0.0]]).expand_as(action)
        )

    def test_speed_input(self):
        cfg = config()
        validate(cfg)
        net = make_policy(cfg)
        s = Dynamics(cfg["flight"]["dynamics"], "cpu").reset(2, 2.1)
        obs = (s.R, s.history, torch.ones(2, 18, 32))
        speed = torch.tensor([3.0, 20.0])
        out = net(*obs, speed)
        self.assertFalse(torch.equal(out[0], out[1]))
        torch.testing.assert_close(torch.jit.script(net)(*obs, speed), out)
        with self.assertRaises(TypeError):
            net(*obs)
        with self.assertRaises(ValueError):
            net(*obs, speed[:, None])
        cfg["policy"]["speed_range"] = [20.0, 3.0]
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_model_interface(self):
        cfg = config()
        validate(cfg)
        pilot = make_policy(cfg)
        depth = torch.full((3, 18, 32), float("inf"))
        s = Dynamics(cfg["flight"]["dynamics"], "cpu").reset(3, 2.0)
        speed = torch.full((3,), 10.0)
        cmd = pilot(s.R, s.history, depth, speed)
        self.assertEqual(cmd.shape, (3, 4))
        self.assertTrue(((cmd[:, 0] > 0) & (cmd[:, 0] < 24)).all())
        self.assertTrue((cmd[:, 1:].abs() <= pilot.max_rate).all())
        scripted = torch.jit.script(pilot)
        torch.testing.assert_close(cmd, scripted(s.R, s.history, depth, speed))


class BatchedFlight(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        self.device = torch.device("cuda:0")
        self.cfg = config()
        self.flight = self.cfg["flight"]
        self.sim = Simulator(self.cfg, self.device)
        self.pilot = make_policy(self.cfg).to(self.device)

    def test_approach_curriculum(self):
        from fpv_train.approach import train_approaches

        train = self.cfg["train"]
        train["approach_steps"] = 2
        validate(self.cfg)
        self.assertEqual(self.sim.dynamics.dt, 1 / 60)
        for graph in (False, True):
            train["cuda_graph"] = graph
            initial = self.pilot.vision[0].weight.detach().clone()
            train_approaches(self.pilot, self.sim, self.cfg, self.device)
            final = self.pilot.vision[0].weight
            self.assertTrue(torch.isfinite(final).all())
            self.assertFalse(torch.equal(initial, final))

    def test_turn_coordination_gradient(self):
        state = self.sim.reset(1)
        v = state.p.new_tensor([[10.0, 2.0, 0.0]], requires_grad=True)
        gate = v.new_tensor([[6.0, 0.0, 2.1, 1.0, 0.0]])
        terms = self.sim.loss(
            state.p,
            v,
            state.R[:, 2, 2],
            v.new_zeros(1, 4),
            gate,
            state.R[:, :2, 0],
            v.new_tensor([10.0]),
        )
        for term in ("braking", "coordination"):
            cost = terms[:, self.sim.loss.names.index(term)]
            grad = torch.autograd.grad(cost.sum(), v, retain_graph=True)[0]
            self.assertGreater(grad[0, 1].item(), 0)

    def test_cruise_starts_include_turns(self):
        tracks = make_tracks(range(64), 300, self.flight, self.device)
        state = self.sim.training_start(tracks, tracks.new_full((64,), 10.0))
        self.assertGreater(state.target.max().item(), 2)
        self.assertGreater(state.v[:, 1].abs().max().item(), 0.5)

    def test_game_parity(self):
        dump = subprocess.check_output(
            [ROOT / "build/training_reference", ROOT / "config/flight.yaml"], text=True
        ).splitlines()
        frames = np.loadtxt(dump[:VISIBLE])
        generated = course(725, VISIBLE, self.flight["random"])
        np.testing.assert_allclose(generated, frames, atol=1e-5, rtol=0)
        raw = np.fromstring(dump[VISIBLE], sep=" ").reshape(18, 2, 32, 2)
        expected = raw.min(axis=(1, 3))
        # The C++ reference uses the game camera, independent of the training lens.
        scene = Simulator(
            load_config(ROOT / "config/train.yaml", ROOT / "config/flight.yaml"), self.device
        ).scene
        state = self.sim.reset(1)
        depth = scene.depth(state, torch.tensor(generated[None], device=self.device))
        np.testing.assert_allclose(depth.cpu()[0], expected, atol=1e-4, rtol=1e-5)
        self.assertFalse(depth.requires_grad)

        data = torch.tensor(np.loadtxt(dump[VISIBLE + 1 :]), dtype=torch.float64)
        commands, expected = data.split([4, 22], dim=1)
        dynamics = Dynamics(self.flight["dynamics"], "cpu", torch.float64)
        state = dynamics.reset(1, self.sim.height)
        trace = []
        for cmd in commands:
            state = dynamics.step(state, cmd[None])
            fields = (state.p, state.v, state.a, state.thrust, state.omega, state.R.flatten(1))
            trace.append(torch.cat(fields, 1))
        self.assertAlmostEqual(dynamics.dt, 1 / 60)
        torch.testing.assert_close(torch.cat(trace), expected, atol=1e-9, rtol=1e-9)

    def test_high_speed_sweep(self):
        # The entire bar is crossed in one frame. Neither endpoint touches it.
        tracks = make_tracks(range(2), 300, self.flight, self.device)
        state = self.sim.reset(2)
        state.p[:, 0] = 5.9
        state.p[1, 1] = 1.9
        state.v[:, 0] = 60.0
        result, _ = self.sim.step(self.pilot, state, tracks, tracks.new_full((2,), 10.0))
        self.assertEqual(result.status.tolist(), [0, -1])
        self.assertEqual(result.target.tolist(), [1, 0])

    def test_main_pilot_at_reference_speed(self):
        directory = ROOT / "models/main"
        cfg = load_config(directory / "config.yaml")
        validate(cfg)
        sim = Simulator(cfg, self.device)
        pilot = torch.jit.load(str(directory / "pilot.ts"), map_location=self.device).eval()
        tracks = make_tracks(range(4), 600, cfg["flight"], self.device)
        speeds = tracks.new_full((4,), sim.reference_speed)
        start = evaluate(sim, pilot, tracks, 10, speeds)
        end = evaluate(sim, pilot, tracks, 600, speeds)
        self.assertEqual(start["min_gates"].item(), 0)
        self.assertEqual(start["mean_abs_y"].item(), 0.0)
        self.assertEqual(end["survival"].item(), 1.0)
        self.assertGreaterEqual(end["min_gates"].item(), 4)
        self.assertLess(end["max_abs_y"].item(), 1.9)

    def test_contacts_crossing_and_terminal_mask(self):
        tracks = make_tracks(range(5), 300, self.flight, self.device)
        state = self.sim.reset(5)
        # Valid centre, swept bar contact, miss, ground contact, backwards crossing.
        state.p[:, 0] = 6.37
        state.p[:, 1] = torch.tensor([0.0, 1.85, 3.0, 0.0, 0.0], device=self.device)
        state.p[3, 2] = 0.01
        state.p[4, 0] = 6.43
        state.v[:, 0] = 5.0
        state.v[4, 0] = -5.0
        speeds = tracks.new_full((5,), 10.0)
        result, row = self.sim.step(self.pilot, state, tracks, speeds)
        self.assertEqual(result.status.tolist(), [0, -1, -2, -1, 0])
        self.assertEqual(result.target.tolist(), [1, 0, 0, 0, 0])
        self.assertTrue(row.alive.all())
        second, row = self.sim.step(self.pilot, result, tracks, speeds)
        self.assertEqual(row.alive.tolist(), [True, False, False, False, True])
        torch.testing.assert_close(second.p[1:4], state.p[1:4])

    def test_aperture_gradient_points_inward(self):
        p = torch.tensor([[6.4, 2.0, 2.1]], device=self.device, requires_grad=True)
        gate = torch.tensor([[6.4, 0.0, 2.1, 1.0, 0.0]], device=self.device)
        loss = self.sim.loss
        terms = loss(
            p,
            torch.zeros_like(p),
            torch.ones(1, device=self.device),
            torch.zeros(1, 4, device=self.device),
            gate,
            p.new_tensor([[1.0, 0.0]]),
            p.new_tensor([10.0]),
        )
        grad = torch.autograd.grad((terms * loss.weights).sum(), p)[0]
        self.assertGreater(grad[0, 1].item(), 0)

    def test_gate_error_backpropagates_to_roll(self):
        # Mirror the goal. A gradient step must steer towards either opening.
        state = self.sim.reset(2)
        goal = state.p.new_tensor([[3.0, 2.0, 2.1, 1.0, 0.0], [3.0, -2.0, 2.1, 1.0, 0.0]])
        action = state.history[:, -1].clone().requires_grad_()
        for _ in range(25):
            state = self.sim.dynamics.step(state, action)
        loss = self.sim.loss
        terms = loss(
            state.p,
            state.v,
            state.R[:, 2, 2],
            torch.zeros_like(action),
            goal,
            state.R[:, :2, 0],
            action.new_full((2,), 10.0),
        )
        grad = torch.autograd.grad((terms * loss.weights).sum(), action)[0]
        # With forward/left/up axes, negative roll accelerates to the left.
        self.assertGreater(grad[0, 1].item(), 0)
        torch.testing.assert_close(grad[0, 1], -grad[1, 1])

    def test_speed_rollout_graph_replays_new_commands(self):
        cfg = config()
        sim = Simulator(cfg, self.device)
        model = make_policy(cfg).to(self.device)
        t = dict(cfg["train"], batch=4, rollout=30, window=20, stride=10)
        tracks = make_tracks(range(4), 30, self.flight, self.device)
        eager = WindowRunner(sim, model, dict(t, cuda_graph=False), tracks)
        graph = WindowRunner(sim, model, t, tracks)
        with self.assertRaises(ValueError):
            graph.backward(tracks, tracks.new_zeros((4, 1)))
        for values in ([3.0, 5.0, 12.0, 20.0], [20.0, 10.0, 6.0, 3.0]):
            speeds = tracks.new_tensor(values)
            start = sim.training_start(tracks, speeds)
            torch.testing.assert_close(start.v[:3, 0], speeds[:3])
            self.assertEqual(start.v[3, 0].item(), 0.0)
            expected = eager.backward(tracks, speeds)
            grad = model.proprio[0].weight.grad[:, -1].clone()
            actual = graph.backward(tracks, speeds)
            self.assertGreater(grad.norm().item(), 0.0)
            torch.testing.assert_close(model.proprio[0].weight.grad[:, -1], grad)
            for key in expected:
                torch.testing.assert_close(expected[key], actual[key])
            with torch.no_grad():
                for _ in range(t["rollout"]):
                    start, _ = sim.step(model, start, tracks, speeds)
            torch.testing.assert_close(start.p, graph.outputs[1].p)

    def test_speed_progress_and_evaluation(self):
        from fpv_train.speed_eval import sweep

        cfg = config()
        sim = Simulator(cfg, self.device)
        model = make_policy(cfg).to(self.device)
        t = make_tracks(range(2), 120, self.flight, self.device)
        speeds = t.new_tensor([3.0, 20.0])
        start = sim.reset(2)
        vel = start.v.clone()
        vel[:, 0] = speeds
        terms = sim.loss(
            start.p,
            vel,
            start.R[:, 2, 2],
            start.history[:, -1],
            t[:, 0],
            forward=start.R[:, :2, 0],
            target_speed=speeds,
        )
        self.assertEqual(terms[:, sim.loss.names.index("progress")].sum().item(), 0.0)
        cfg["train"].update(speed_steps=2)
        from fpv_train.approach import train_approaches

        initial = model.proprio[0].weight[:, -1].detach().clone()
        train_approaches(model, sim, cfg, self.device, vary_speed=True)
        self.assertFalse(torch.equal(model.proprio[0].weight[:, -1], initial))
        for sequence in (True, False):
            results = sweep(sim, model, t, [3.0, 20.0], 1, 0, sequence=sequence)
            for row in results:
                self.assertEqual(row["starts"], row["survived"] + row["miss"] + row["contact"])
            self.assertEqual(results[1]["starts"], results[0]["survived"] if sequence else 2)

    def test_overlap_and_cuda_graph(self):
        t = dict(self.cfg["train"], batch=6, rollout=60, window=30, stride=15)
        tracks = make_tracks(range(6), t["rollout"], self.flight, self.device)
        eager = WindowRunner(self.sim, self.pilot, dict(t, cuda_graph=False), tracks)
        graph = WindowRunner(self.sim, self.pilot, dict(t, cuda_graph=True), tracks)
        speeds = tracks.new_full((6,), 10.0)
        for batch in (tracks, tracks.flip(0)):
            expected = eager.backward(batch, speeds)
            grads = [p.grad.clone() for p in self.pilot.parameters()]
            actual = graph.backward(batch, speeds)
            for k in expected:
                torch.testing.assert_close(actual[k], expected[k])
            for p, ref in zip(self.pilot.parameters(), grads):
                torch.testing.assert_close(p.grad, ref, atol=2e-6, rtol=1e-4)
            self.assertGreater(sum(g.norm().item() for g in grads), 0)
            # Compare the final boundary with an uninterrupted closed-loop rollout.
            with torch.no_grad():
                full = self.sim.training_start(batch, speeds)
                for _ in range(t["rollout"]):
                    full, _ = self.sim.step(self.pilot, full, batch, speeds)
            for x, ref in zip(graph.outputs[1], full):
                torch.testing.assert_close(x, ref)
                self.assertFalse(x.requires_grad)


if __name__ == "__main__":
    unittest.main()
