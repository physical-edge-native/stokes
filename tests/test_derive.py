"""Tests of arm A4g and of evaluating an arm from another arm's saved models (stokes/protocol.py, #100).
Code checks, not results. Written by an AI assistant (Claude Code)."""

import copy
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stokes import data, models, protocol

CFG = protocol.CONFIGS["ci"]


def a3_model(kind):
    ad = protocol.A3Adapter(kind, CFG)
    ad.set_a1(protocol.run("A1", kind, CFG))
    return ad.make(0)


class A4gTests(unittest.TestCase):
    def test_no_classical_region_is_a3_bit_for_bit(self):
        for kind in ("heat", "wave"):
            model = a3_model(kind)
            ad = protocol.A4gbAdapter(kind, CFG)
            ad.threshold = 0.0  # no region changes by less than zero: every region is learned
            ref_ad = protocol.A3Adapter(kind, CFG)
            sc = data.scenario(kind, CFG.n, CFG.steps, CFG.master_seed, "test", 0)
            arm, ref = ad.arm(model, sc), ref_ad.arm(model, sc)
            s, r = arm.start(sc.initial), ref.start(sc.initial)
            for t in range(4):
                s, r = arm.step(s, sc.source_field(t)), ref.step(r, sc.source_field(t))
            self.assertTrue((arm.field(s) == ref.field(r)).all(), kind)
            self.assertEqual(arm.classical_region_steps, 0)

    def test_classical_regions_take_no_correction(self):
        for kind in ("heat", "wave"):
            model = a3_model(kind)
            sc = data.scenario(kind, CFG.n, CFG.steps, CFG.master_seed, "test", 0)
            p = CFG.n // CFG.region
            mask = np.zeros((p, p), dtype=bool)
            mask[0, 0] = True
            a4g = models.SwarmA4(model, kind, sc.h, sc.dt, CFG.region, mask)
            rng = np.random.default_rng(3)
            hist = tuple(rng.normal(size=(CFG.n, CFG.n)) for _ in range(model.levels))
            q = sc.source_field(0)
            u = hist if model.levels > 1 else hist[0]
            out = a4g.step(u, q)
            classical = models.classical_step(kind, model.faces, sc.h, sc.dt, hist, q)
            learned = model.step(u, q)
            inside = models.expand_mask(mask, CFG.region)
            self.assertTrue((out[inside] == classical[inside]).all())
            self.assertTrue((out[~inside] == learned[~inside]).all())
            # the global model still sees the classical region: changing it changes the learned regions' step
            moved = tuple(h.copy() for h in hist)
            moved[0][:CFG.region, :CFG.region] += 1.0
            u2 = moved if model.levels > 1 else moved[0]
            self.assertFalse((a4g.step(u2, q)[~inside] == out[~inside]).all())

    def test_both_rules_are_arms_with_details_and_counts(self):
        self.assertIn("A4ga", protocol.ARMS)
        self.assertIn("A4gb", protocol.ARMS)
        ad = protocol.A4gbAdapter("heat", CFG)
        self.assertEqual(ad.name, "A4gb")
        self.assertGreater(ad.threshold, 0.0)
        self.assertEqual(protocol.A4gAdapter("heat", CFG).name, "A4ga")


class DeriveTests(unittest.TestCase):
    def test_derived_a4_equals_a4_trained_again_and_a4g_runs(self):
        for kind in ("heat", "wave"):
            with tempfile.TemporaryDirectory() as base2, tempfile.TemporaryDirectory() as base3, \
                    tempfile.TemporaryDirectory() as own:
                a2 = protocol.run("A2", kind, CFG, state_dir=base2)
                for arm in ("A4a", "A4b"):
                    trained = protocol.run(arm, kind, CFG)
                    derived = protocol.derive(arm, a2, base2)
                    self.assertEqual([s["errors"] for s in derived["seeds"]],
                                     [s["errors"] for s in trained["seeds"]], arm)
                    self.assertEqual(derived["summary"], trained["summary"])
                    self.assertEqual(derived["counts"], trained["counts"])
                    self.assertEqual(derived["arm_details"], trained["arm_details"])
                    self.assertEqual(derived["derived_from"]["arm"], "A2")
                    self.assertEqual(len(derived["seeds"][0]["model_sha256"]), 64)
                a1 = protocol.run("A1", kind, CFG)
                a3 = protocol.run("A3", kind, CFG, a1_record=a1, state_dir=base3)
                first = protocol.derive("A4ga", a3, base3, state_dir=own)
                again = protocol.derive("A4ga", a3, base3, state_dir=own)  # continues from the saved seeds
                self.assertEqual(first["seeds"], again["seeds"])
                self.assertEqual(first["arm_details"]["global_limit"], a3["arm_details"]["global_limit"])
                self.assertEqual(first["counts"]["central"], models.dense_flops(
                    pickle.loads((Path(base3) / "model-seed0.pkl").read_bytes()).glob.widths, 1))
                self.assertTrue(0.0 <= first["counts"]["classical_share"] <= 1.0)

    def test_a_changed_model_or_a_wrong_base_is_refused(self):
        with tempfile.TemporaryDirectory() as base:
            a2 = protocol.run("A2", "heat", CFG, state_dir=base)
            f = Path(base) / "model-seed0.pkl"
            model = pickle.loads(f.read_bytes())
            model.net.weights[0][0, 0] += 1e-9
            f.write_bytes(pickle.dumps(model))
            with self.assertRaises(ValueError):
                protocol.derive("A4a", a2, base)
            with self.assertRaises(ValueError):
                protocol.derive("A4ga", a2, base)  # A4g needs A3's record
            with self.assertRaises(ValueError):
                protocol.derive("A2", a2, base)
            other = copy.deepcopy(a2)
            other["config"]["epochs"] += 1
            with self.assertRaises(ValueError):
                protocol.derive("A4a", other, base)


if __name__ == "__main__":
    unittest.main()
