"""Tests of the harness (stokes/harness.py). They check the code, not results. Written by an AI assistant (Claude Code)."""

import unittest

import numpy as np

from stokes import data, harness, models


def heat_case(n=17, steps=80, index=0):
    s = data.scenario("heat", n, steps, 3, "test", index)
    return s, list(data.trajectory(s)), data.sensors(n, 4, 3)


class EvaluationTests(unittest.TestCase):
    def test_reference_arm_is_exact_only_on_its_own_grid(self):
        # On truth computed on the comparison grid itself (refine 1), the classical stencil is exact; on the 2x finer
        # truth of the design record (#45) it is not, so a learned correction has something to learn.
        s, _, _ = heat_case()
        arm = harness.ReferenceArm(s)
        own = list(data.trajectory(s, refine=1))
        st = arm.start(own[0])
        for t in range(26):
            st = arm.step(st, s.source_field(t))
        self.assertEqual(harness.e_num(arm.field(st), own[26]), 0.0)

    def test_classical_step_is_not_exact_against_the_finer_truth(self):
        # Condition 3 of the coordinator's decision on #45: the flaw (classical solver = data generator) must not
        # come back silently. One classical step from the true field, against the finer truth, errs above rounding.
        for kind in ("heat", "wave"):
            s = data.scenario(kind, 17, 40, 3, "test", 2)
            fine = list(data.trajectory(s))
            arm = harness.ReferenceArm(s)
            st = arm.start(fine[20])
            if kind == "wave":  # continue from two true levels, past the start step
                st.p[1:-1, 1:-1] = fine[19]
                st.steps = 1
            st = arm.step(st, s.source_field(20))
            err = harness.e_num(arm.field(st), fine[21])
            self.assertGreater(err, 1e-8, kind)

    def test_wave_reference_and_a_field_arm_run_through_evaluate(self):
        s = data.scenario("wave", 17, 60, 3, "test", 1)
        fields, pos = list(data.trajectory(s)), data.sensors(17, 4, 3)
        err = harness.evaluate(harness.ReferenceArm(s), s, fields, pos, starts=[30], horizons=(1, 4, 16))
        self.assertTrue(all(np.isfinite(v) for v in err.values()))
        hs, hfields, hpos = heat_case()
        a2 = models.SwarmA2.create(hs.faces(), seed=1, width=4)
        err = harness.evaluate(harness.FieldArm(a2), hs, hfields, hpos, starts=[20], horizons=(1, 4))
        self.assertEqual(sorted(err), [1, 4])

    def test_assimilation_lowers_the_error_of_a_wrong_start(self):
        s, fields, pos = heat_case()
        arm = harness.ReferenceArm(s)
        early = harness.evaluate(arm, s, fields, pos, starts=[1], horizons=(1,))
        late = harness.evaluate(arm, s, fields, pos, starts=[60], horizons=(1,))
        self.assertLess(late[1], early[1])

    def test_evaluate_is_deterministic_and_checks_the_length(self):
        s, fields, pos = heat_case()
        arm = harness.ReferenceArm(s)
        a = harness.evaluate(arm, s, fields, pos, starts=[20, 40], horizons=(1, 4, 16), noise=0.01, seed=2)
        b = harness.evaluate(arm, s, fields, pos, starts=[20, 40], horizons=(1, 4, 16), noise=0.01, seed=2)
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            harness.evaluate(arm, s, fields, pos, starts=[70], horizons=(16,))

    def test_first_horizon_over(self):
        self.assertEqual(harness.first_horizon_over({1: 0.01, 4: 0.04, 16: 0.06, 64: 0.2}), 16)
        self.assertIsNone(harness.first_horizon_over({1: 0.01, 4: 0.02}))

    def test_nudge_rule(self):
        u = np.zeros((3, 3))
        out = harness.nudge(u, np.array([[1, 2]]), np.array([4.0]), gamma=0.25)
        self.assertEqual(out[1, 2], 1.0)
        self.assertEqual(u[1, 2], 0.0)  # the input is not changed


class TrainingTests(unittest.TestCase):
    def test_curve_records_epochs_and_operations(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(300, 4)), rng.normal(size=(300, 1))
        net = models.MLP([4, 6, 6, 1], seed=1)
        curve = harness.train(net, x, y, x[:50], y[:50], lr=1e-2, batch=64, epochs=3, seed=4)
        self.assertEqual([r[0] for r in curve.rows], [1, 2, 3])
        per_epoch = sum(models.train_step_flops([4, 6, 6, 1], b) for b in (64, 64, 64, 64, 44))
        self.assertEqual([r[1] for r in curve.rows], [per_epoch, 2 * per_epoch, 3 * per_epoch])
        self.assertEqual(curve.at_operations(2 * per_epoch + 1)[0], 2)
        self.assertEqual(curve.at_epoch(3)[1], 3 * per_epoch)
        with self.assertRaises(ValueError):
            harness.train(net, x, y, x, y, 1e-3, 64, 201, 0)

    def test_training_is_deterministic(self):
        rng = np.random.default_rng(5)
        x, y = rng.normal(size=(200, 3)), rng.normal(size=(200, 1))
        runs = []
        for _ in range(2):
            net = models.MLP([3, 5, 5, 1], seed=2)
            runs.append(harness.train(net, x, y, x, y, 3e-3, 32, 2, seed=9).rows)
        self.assertEqual(runs[0], runs[1])

    def test_eight_trials(self):
        self.assertEqual(len(harness.TRIALS), 8)
        self.assertEqual(len(set(harness.TRIALS)), 8)


class SummaryTests(unittest.TestCase):
    def test_summary_and_differ(self):
        self.assertEqual(harness.summary([3, 1, 2, 5, 4]), {"median": 3.0, "low": 1.0, "high": 5.0, "seeds": 5})
        self.assertTrue(harness.differ([1, 2, 3, 2, 1], [4, 5, 6, 5, 4]))
        self.assertFalse(harness.differ([1, 2, 3, 2, 4], [4, 5, 6, 5, 4]))  # ranges touch at 4: overlap
        self.assertFalse(harness.differ([1, 2, 3, 2], [7, 8, 9, 8]))  # fewer than 5 seeds: no difference shown


if __name__ == "__main__":
    unittest.main()
