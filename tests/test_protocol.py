"""Tests of the run driver (stokes/protocol.py) on its CI configuration. Its numbers are never results.
Written by an AI assistant (Claude Code)."""

import dataclasses
import json
import os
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
        self.assertEqual(sorted(protocol.ARMS), ["A1", "A2", "A5", "R"])
