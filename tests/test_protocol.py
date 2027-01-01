"""Tests of the run driver (stokes/protocol.py) on its CI configuration. Its numbers are never results.
Written by an AI assistant (Claude Code)."""

import dataclasses
import json
import os
import sys
import tempfile
import unittest

from stokes import protocol


class ProtocolTests(unittest.TestCase):
    def test_fixed_sample_is_reproducible_and_the_same_for_both_fields(self):
        cfg = protocol.CONFIGS["full"]
        a = protocol.training_sample(cfg, levels=1)
        self.assertEqual(a, protocol.training_sample(cfg, levels=2))  # the same for every arm and field level
        self.assertEqual(len(a), 50 * 20)
        self.assertEqual(len({i for i, _ in a}), 50)
        self.assertTrue(all(1 <= t < cfg.steps for _, t in a))
        self.assertEqual(protocol.SAMPLE_SEED, 20261216)

    def test_full_configuration_matches_the_design_record(self):
        cfg = protocol.CONFIGS["full"]
        self.assertEqual((cfg.n, cfg.sample_trajectories, cfg.sample_steps, cfg.epochs, cfg.seeds, len(cfg.trials)),
                         (128, 50, 20, 200, 5, 8))
        self.assertEqual(cfg.horizons, (1, 4, 16, 64, 256))

    def test_choose_trial_rule_and_tie_break(self):
        t = [{"final_validation_loss": 0.5, "parameters": 10}, {"final_validation_loss": 0.2, "parameters": 30},
             {"final_validation_loss": 0.2 + 5e-13, "parameters": 20}, {"final_validation_loss": 0.3, "parameters": 1}]
        self.assertEqual(protocol.choose_trial(t), (2, True))  # tie within 1e-12: fewer parameters
        t[2]["parameters"] = 30
        self.assertEqual(protocol.choose_trial(t), (1, True))  # then the lower index
        t[2]["final_validation_loss"] = 0.25
        self.assertEqual(protocol.choose_trial(t), (1, False))

    def test_scales_come_from_the_training_sample_only(self):
        cfg = protocol.CONFIGS["ci"]
        ad = protocol.A2Adapter("heat", cfg)
        items = protocol.gather(cfg, "heat", "train", protocol.training_sample(cfg, 1), 1)
        s1 = ad.fit_scales(ad.make(0), items)
        other = dataclasses.replace(cfg, validation=1, validation_steps=2)
        ad2 = protocol.A2Adapter("heat", other)
        self.assertEqual(s1, ad2.fit_scales(ad2.make(0), items))

    def test_ci_run_end_to_end_records_every_trial_and_seed(self):
        cfg = protocol.CONFIGS["ci"]
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("heat", "wave"):
                path = os.path.join(tmp, f"{kind}.json")
                rec = protocol.run("A2", kind, cfg, path)
                with open(path) as f:
                    self.assertEqual(json.load(f)["arm"], "A2")
                self.assertEqual(len(rec["trials"]), len(cfg.trials))
                self.assertEqual(len(rec["seeds"]), cfg.seeds)
                self.assertEqual(sorted(rec["summary"]), sorted(str(k) for k in cfg.horizons))
                self.assertEqual(rec["error_label"], "error against the 2x finer reference (numerical)")
                self.assertIn("not a result", rec["status"])
                self.assertTrue(all(len(t["curve"]) == cfg.epochs for t in rec["trials"]))


if __name__ == "__main__":
    unittest.main()


class MoreArmsTests(unittest.TestCase):
    def test_a1_width_search_a5_and_reference_on_the_ci_configuration(self):
        cfg = protocol.CONFIGS["ci"]
        rec = protocol.run("A1", "heat", cfg)
        ws = rec["width_search"]
        self.assertIn(ws["width"], cfg.a1_widths)
        self.assertEqual(len(rec["trials"]) % len(cfg.trials), 0)  # every width searched has all its trials
        self.assertTrue(all("width" in t for t in rec["trials"]))
        rec = protocol.run("A5", "wave", cfg)
        self.assertEqual(len(rec["seeds"]), cfg.seeds)
        rec = protocol.run("R", "heat", cfg)
        self.assertEqual(rec["trials"], [])
        self.assertIn("skipped", rec["trial_step"])
        self.assertEqual(rec["counts"]["parameters"], 0)
        self.assertEqual(sorted(protocol.ARMS), ["A1", "A2", "A3", "A4a", "A4b", "A4ga", "A4gb", "A5", "A6", "R"])


class A4Tests(unittest.TestCase):
    def test_both_rules_run_end_to_end_and_store_their_details(self):
        cfg = protocol.CONFIGS["ci"]
        for kind in ("heat", "wave"):
            a2 = protocol.run("A2", kind, cfg)
            for arm in ("A4a", "A4b"):
                rec = protocol.run(arm, kind, cfg)
                d = rec["arm_details"]
                self.assertEqual(d["rule"], arm[-1])
                self.assertEqual(len(d["per_scenario_classical_share"]), cfg.test)
                self.assertTrue(all(0.0 <= p["share"] <= 1.0 for p in d["per_scenario_classical_share"]))
                self.assertTrue(0.0 <= rec["counts"]["classical_share"] <= 1.0)
                # trained exactly as A2: the same trials and the same chosen trial
                self.assertEqual([t["curve"] for t in rec["trials"]], [t["curve"] for t in a2["trials"]])
                if arm == "A4b":
                    self.assertGreater(d["rule_b_threshold"], 0.0)
                    self.assertEqual(d["rule_b_fraction"], 0.01)
                else:
                    self.assertIsNone(d["rule_b_threshold"])

    def test_rule_b_with_a_zero_threshold_matches_a2(self):
        cfg = protocol.CONFIGS["ci"]
        ad = protocol.A4bAdapter("heat", cfg)
        ad.threshold = 0.0  # no region changes by less than zero: every region is learned
        a2 = protocol.A2Adapter("heat", cfg)
        model = a2.make(0)
        sc = protocol.data.scenario("heat", cfg.n, cfg.steps, cfg.master_seed, "test", 0)
        u = sc.initial
        q = sc.source_field(0)
        arm, ref = ad.arm(model, sc), a2.arm(model, sc)
        s, r = arm.start(u), ref.start(u)
        for _ in range(3):
            s, r = arm.step(s, q), ref.step(r, q)
        self.assertTrue((arm.field(s) == ref.field(r)).all())
        self.assertEqual(arm.classical_region_steps, 0)

    def test_rule_b_with_a_huge_threshold_is_classical_after_the_first_step(self):
        cfg = protocol.CONFIGS["ci"]
        ad = protocol.A4bAdapter("heat", cfg)
        ad.threshold = 1e30
        model = ad.make(0)
        sc = protocol.data.scenario("heat", cfg.n, cfg.steps, cfg.master_seed, "test", 0)
        arm = ad.arm(model, sc)
        s = arm.start(sc.initial)
        for _ in range(3):
            s = arm.step(s, sc.source_field(0))
        p = (cfg.n // cfg.region) ** 2
        self.assertEqual((arm.region_steps, arm.classical_region_steps), (3 * p, 2 * p))


class A3DriverTests(unittest.TestCase):
    def test_a3_end_to_end_with_its_limit_from_the_a1_record(self):
        cfg = protocol.CONFIGS["ci"]
        for kind in ("heat", "wave"):
            a1 = protocol.run("A1", kind, cfg)
            rec = protocol.run("A3", kind, cfg, a1_record=a1)
            lim = rec["arm_details"]["global_limit"]
            self.assertEqual(lim["limit"], protocol.a1_parameters(a1) // 10)
            self.assertLessEqual(rec["counts"]["parameters_central"], lim["limit"])
            self.assertEqual(len(rec["trials"]), len(cfg.trials))
            self.assertEqual(len(rec["seeds"]), cfg.seeds)
            self.assertTrue(all(len(t["curve"]) == cfg.epochs for t in rec["trials"]))
            ops = [r[1] for r in rec["seeds"][0]["curve"]]
            self.assertEqual(ops, sorted(ops))
        with self.assertRaises(ValueError):
            protocol.run("A3", "heat", cfg)
        with self.assertRaises(ValueError):
            protocol.run("A3", "wave", cfg, a1_record=protocol.run("A1", "heat", cfg))


class A6DriverTests(unittest.TestCase):
    def test_a6_end_to_end_with_its_width_search(self):
        cfg = protocol.CONFIGS["ci"]
        for kind in ("heat", "wave"):
            rec = protocol.run("A6", kind, cfg)
            ws = rec["width_search"]
            self.assertIn(ws["width"], cfg.a6_widths)
            self.assertIn("#47", ws["rule"])
            self.assertEqual(len(rec["trials"]) % len(cfg.trials), 0)
            self.assertEqual(len(rec["seeds"]), cfg.seeds)
            self.assertIn("token_per_device", rec["counts"])
            ops = [r[1] for r in rec["seeds"][0]["curve"]]
            self.assertEqual(ops, sorted(ops))


def _comparable(rec):
    rec = json.loads(json.dumps(rec))
    for k in ("wall_clock_seconds_for_reference_only", "machine", "state_dir_models"):
        rec.pop(k, None)
    return rec


class ResumeTests(unittest.TestCase):
    def test_a_run_stopped_after_its_trials_continues_to_the_same_record(self):
        cfg = protocol.CONFIGS["ci"]
        whole = _comparable(protocol.run("A2", "heat", cfg))
        with tempfile.TemporaryDirectory() as tmp:
            protocol.run("A2", "heat", cfg, state_dir=tmp)
            for f in os.listdir(tmp):
                if f.startswith("seed-") or f.startswith("model-"):
                    os.remove(os.path.join(tmp, f))  # as if stopped after the trials
            self.assertEqual(_comparable(protocol.run("A2", "heat", cfg, state_dir=tmp)), whole)
            self.assertEqual(_comparable(protocol.run("A2", "heat", cfg, state_dir=tmp)), whole)  # all saved
            self.assertEqual(len([f for f in os.listdir(tmp) if f.startswith("model-")]), cfg.seeds)
            self.assertFalse([f for f in os.listdir(tmp) if f.endswith(".ckpt")])  # dropped once saved
            with self.assertRaises(ValueError):
                protocol.run("A2", "wave", cfg, state_dir=tmp)  # another run's directory

    @unittest.skipUnless(sys.platform.startswith("linux"), "fork-based processes are used on Linux runs only")
    def test_parallel_processes_give_the_same_record(self):
        cfg = protocol.CONFIGS["ci"]
        for arm in ("A2", "A6"):
            one = _comparable(protocol.run(arm, "wave", cfg))
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(_comparable(protocol.run(arm, "wave", cfg, state_dir=tmp, jobs=2)), one)


class _StopAfter(protocol.harness.Checkpoint):
    """Saves every epoch and stops the training (as a killed run would) right after saving epoch `stop`."""

    def __init__(self, path, stop):
        super().__init__(path, every_seconds=0.0)
        self.stop = stop

    def maybe_save(self, state, final=False):
        super().maybe_save(state, final)
        if state["epoch"] == self.stop:
            raise KeyboardInterrupt


def _arrays(obj, seen=None):
    """Every array reachable from obj (fields, lists, dicts), in a fixed order."""
    import numpy as np
    if isinstance(obj, np.ndarray):
        return [obj]
    if isinstance(obj, (list, tuple)):
        return [a for o in obj for a in _arrays(o)]
    if isinstance(obj, dict):
        return [a for k in sorted(obj) for a in _arrays(obj[k])]
    if hasattr(obj, "__dict__"):
        return _arrays(vars(obj))
    return []


class CheckpointTests(unittest.TestCase):
    def test_a_training_stopped_part_way_continues_to_the_same_result(self):
        import dataclasses as dc
        cfg = dc.replace(protocol.CONFIGS["ci"], epochs=4)
        for name, kind in (("A2", "heat"), ("A3", "wave"), ("A6", "heat")):
            ad = protocol.ARMS[name](kind, cfg)
            if name == "A3":
                ad.set_a1(protocol.run("A1", kind, protocol.CONFIGS["ci"]) | {"config": dc.asdict(cfg)})
            items = protocol.gather(cfg, kind, "train", protocol.training_sample(cfg, ad.levels), ad.levels)

            def fresh():
                m = ad.make(1)
                sc = ad.fit_scales(ad.make(1), items)
                ad.apply_scales(m, sc)
                x, y = ad.pairs(m, items, sc)
                return m, x, y

            m1, x, y = fresh()
            whole = ad.train(m1, x, y, x, y, 1e-2, 4, cfg.epochs, 1)
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "t.ckpt")
                m2, x, y = fresh()
                with self.assertRaises(KeyboardInterrupt):
                    ad.train(m2, x, y, x, y, 1e-2, 4, cfg.epochs, 1, checkpoint=_StopAfter(path, 2))
                m3, x, y = fresh()  # a new process: a new model, continued from the file
                again = ad.train(m3, x, y, x, y, 1e-2, 4, cfg.epochs, 1,
                                 checkpoint=protocol.harness.Checkpoint(path, every_seconds=0.0))
            self.assertEqual(again.rows, whole.rows, name)
            a, b = _arrays(m3), _arrays(m1)
            self.assertEqual(len(a), len(b))
            self.assertTrue(len(a) > 0 and all(u.shape == v.shape and (u == v).all() for u, v in zip(a, b)), name)


class MemoryTests(unittest.TestCase):
    """#71: the full runs' memory. Chunked validation, preallocated pairs and a pool that fails instead of hanging."""

    def test_chunked_prediction_is_the_one_piece_forward_within_rounding(self):
        # Not bit-equal in general: BLAS takes other kernels for other row-block sizes (a 1-row chunk is a
        # matrix-vector product), which changes the last bits (measured up to 9e-16 here). The validation loss only
        # chooses a trial (ties within 1e-12, #57) and is reported, so 1e-12 relative is the tolerance. A run is
        # still deterministic: the chunk size is fixed (PREDICT_ROWS), and a set of at most PREDICT_ROWS rows (every
        # CI-config run) is one chunk, the same product as before.
        import numpy as np
        from stokes import harness, models
        net = models.MLP([10, 24, 24, 1], 3)
        x = np.random.default_rng(1).normal(size=(1001, 10))
        whole = net.forward(x)[0]
        for rows in (1, 7, 1000, 1001, 5000):
            np.testing.assert_allclose(harness.predict(net, x, rows), whole, rtol=1e-12, atol=1e-12 * np.abs(whole).max())
        self.assertTrue(np.array_equal(harness.predict(net, x, 5000), whole))
        self.assertGreaterEqual(harness.PREDICT_ROWS, 2 * 4 * 16 * 16)  # the CI config's validation set, one chunk

    def test_stacked_pairs_equal_concatenation(self):
        import numpy as np
        rng = np.random.default_rng(2)
        parts = [rng.normal(size=(6, 3)) for _ in range(4)]
        ys = [rng.normal(size=(6, 1)) for _ in range(4)]
        x, y = protocol._stack([lambda p=p: p for p in parts], [lambda p=p: p for p in ys])
        self.assertTrue(np.array_equal(x, np.concatenate(parts)))
        self.assertTrue(np.array_equal(y, np.concatenate(ys)))

    @unittest.skipUnless(sys.platform.startswith("linux"), "fork-based jobs; parallel runs are made on Linux")
    def test_a_dead_worker_raises_instead_of_hanging(self):
        from concurrent.futures.process import BrokenProcessPool

        def die(i):
            if i == 1:
                os._exit(1)
            return {"i": i}

        store = protocol._Store(None, "A2", "heat", protocol.CONFIGS["ci"])
        with self.assertRaises(BrokenProcessPool):
            store.many(["a", "b", "c"], die, jobs=2)


class ScalesTests(unittest.TestCase):
    """#82: the trained model carries the scales fitted on the training sample, not the unit scales raw() sets."""

    def test_saved_models_carry_the_fitted_scales(self):
        import pickle
        import numpy as np
        cfg = protocol.CONFIGS["ci"]
        for arm in ("A2", "A4a", "A4b", "A5", "A6"):
            with tempfile.TemporaryDirectory() as tmp:
                protocol.run(arm, "heat", cfg, state_dir=tmp)
                from pathlib import Path
                fitted = {f.name: json.loads(f.read_text()) for f in Path(tmp).glob("scales-*.json")}
                self.assertTrue(fitted, arm)
                with open(os.path.join(tmp, "model-seed0.pkl"), "rb") as h:
                    model = pickle.load(h)
                match = [v for v in fitted.values()
                         if np.array_equal(np.asarray(model.scale_in), np.asarray(v["scale_in"]))
                         and model.scale_out == v["scale_out"]]
                self.assertTrue(match, arm)
                self.assertFalse(np.all(np.asarray(model.scale_in) == 1.0) and model.scale_out == 1.0, arm)

    def test_the_a2_step_predicts_the_trained_change(self):
        import numpy as np
        from stokes import models
        cfg = protocol.CONFIGS["ci"]
        ad = protocol.A2Adapter("heat", cfg)
        items = protocol.gather(cfg, "heat", "train", protocol.training_sample(cfg, 1)[:2], 1)
        model = ad.make(0)
        scales = ad.fit_scales(ad.make(0), items)
        ad.apply_scales(model, scales)
        x, y = ad.pairs(model, items, scales)
        ad.apply_scales(model, scales)
        h, q, _ = items[0]
        n = h[0].size
        want = h[0] + (model.net.forward(x[:n])[0][:, 0] * scales["scale_out"]).reshape(h[0].shape)
        got = model.step(h[0], q)
        inner = (slice(1, -1), slice(1, -1))  # away from the Dirichlet faces, which step() resets
        self.assertTrue(np.allclose(got[inner], want[inner], rtol=0, atol=1e-12))


class ReevaluateTests(unittest.TestCase):
    """#84: a run made with the fault of #82 and then re-evaluated equals a run made after the fix."""

    def test_reevaluated_record_equals_a_fixed_run(self):
        import pickle
        from pathlib import Path
        cfg = protocol.CONFIGS["ci"]
        for arm in ("A2", "A6"):
            with tempfile.TemporaryDirectory() as tmp:
                fixed = protocol.run(arm, "heat", cfg, state_dir=tmp)
                broken = json.loads(json.dumps(fixed))
                for k in range(cfg.seeds):  # the fault: models saved with unit scales, errors from them
                    f = Path(tmp) / f"model-seed{k}.pkl"
                    m = pickle.loads(f.read_bytes())
                    m.scale_in, m.scale_out = m.scale_in * 0 + 1.0, 1.0
                    f.write_bytes(pickle.dumps(m))
                    broken["seeds"][k]["errors"] = {h: -1.0 for h in broken["seeds"][k]["errors"]}
                again = protocol.reevaluate(broken, tmp)
                for k in range(cfg.seeds):
                    self.assertEqual(again["seeds"][k]["errors"], fixed["seeds"][k]["errors"], arm)
                    self.assertEqual(again["seeds"][k]["first_horizon_over_epsilon"],
                                     fixed["seeds"][k]["first_horizon_over_epsilon"])
                    self.assertEqual(again["seeds"][k]["curve"], fixed["seeds"][k]["curve"])
                self.assertEqual(again["summary"], fixed["summary"])
                self.assertIn("reevaluated", again)
                m = pickle.loads((Path(tmp) / "model-seed0.pkl").read_bytes())
                self.assertEqual(m.scale_out, fixed["scales"]["scale_out"])

    def test_other_arms_are_refused(self):
        with self.assertRaises(ValueError):
            protocol.reevaluate({"arm": "A4a"}, "unused")


class ResumableReevaluateTests(unittest.TestCase):
    """#86: a re-evaluation stopped after some seeds continues to the same record."""

    def test_stopped_reevaluation_continues(self):
        from pathlib import Path
        cfg = protocol.CONFIGS["ci"]
        with tempfile.TemporaryDirectory() as tmp:
            record = protocol.run("A2", "heat", cfg, state_dir=tmp)
            whole = protocol.reevaluate(record, tmp)
            saved = sorted(p.name for p in Path(tmp).glob("reeval-seed-*.json"))
            self.assertEqual(len(saved), cfg.seeds)
            os.remove(Path(tmp) / saved[-1])  # as if stopped before the last seed
            again = protocol.reevaluate(record, tmp)
            self.assertEqual(again["seeds"], whole["seeds"])
            self.assertEqual(again["summary"], whole["summary"])
