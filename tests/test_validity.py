"""Tests of the validity checks (issue #81). Written by an AI assistant (Claude Code)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stokes import data, models, protocol, validity
from stokes.stencils import DIRICHLET, ZERO_GRAD, Face

ROOT = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location("validity_script", ROOT / "scripts" / "validity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HaloTests(unittest.TestCase):
    def test_region_halos_equal_the_whole_grid_padding(self):
        rng = np.random.default_rng(0)
        u = rng.normal(size=(12, 12))
        faces = [Face(DIRICHLET, 0.5), Face(ZERO_GRAD), Face(ZERO_GRAD), Face(DIRICHLET, -1.0)]
        whole = models.SwarmA2.create(faces)._pad(u)
        for bj in range(3):
            for bi in range(3):
                p = validity.region_padded(u, faces, 4, bj, bi)
                np.testing.assert_array_equal(p, whole[bj * 4:bj * 4 + 6, bi * 4:bi * 4 + 6])

    def test_split_reference_equals_single_domain_with_sources(self):
        cfg = protocol.CONFIGS["ci"]
        sc = data.scenario("heat", cfg.n, cfg.steps, cfg.master_seed, "test", 0)
        self.assertEqual(validity.v1_reference_split(sc, 8, 30)["status"], "pass")

    def test_order_of_the_reference_is_about_two(self):
        sc = data.scenario("heat", 32, 64, 2026, "test", 0)
        self.assertEqual(validity.v2_reference_order(sc, [16, 64])["status"], "pass")

    def test_a2_needs_the_diagonal_neighbours(self):
        cfg = protocol.CONFIGS["ci"]
        m = models.SwarmA2.create(data.scenario("heat", 16, 4, 1, "test", 0).faces(), width=4)
        e = validity.v3_counts_a2(m, cfg.n, cfg.region, {})["evidence"]
        self.assertEqual(e["values_received_largest_region"]["way1_enumeration"], 2 * 8 + 1)  # 2x2 regions
        self.assertEqual(e["operations_largest_region"]["way1_running"], e["operations_largest_region"]["way2_shapes"])


class ReportTests(unittest.TestCase):
    def test_report_on_a_ci_run(self):
        cfg = protocol.CONFIGS["ci"]
        with tempfile.TemporaryDirectory() as d:
            rec = protocol.run("A2", "heat", cfg, state_dir=d)
            rep = _script().report(json.loads(json.dumps(rec)), d, skip_v9=True)
        st = {e["check"]: e["status"] for e in rep["checks"]}
        self.assertEqual(sorted(st), sorted(f"V{k}" for k in range(1, 12)))
        self.assertEqual([e["check"] for e in rep["checks"]], [f"V{k}" for k in range(1, 12)])
        for k in ("V1", "V4", "V5", "V6"):
            self.assertEqual(st[k], "pass", k)
        self.assertEqual((st["V7"], st["V8"], st["V10"], st["V9"], st["V11"]),
                         ("not applicable", "not applicable", "not applicable", "pending", "pending"))
        self.assertNotEqual(rep["overall"], "pass")


if __name__ == "__main__":
    unittest.main()


class CommittedValidityReportTests(unittest.TestCase):
    def test_the_committed_a2_heat_report_passes_every_check(self):
        out = Path(__file__).resolve().parent.parent / "results" / "a2-heat-full"
        rep = json.loads((out / "validity.json").read_text())
        rec = json.loads((out / "record.json").read_text())
        self.assertEqual(rep["record"]["stokes_commit"], rec["machine"]["stokes_commit"])
        self.assertEqual([e["check"] for e in rep["checks"]], [f"V{k}" for k in range(1, 12)])
        self.assertEqual(rep["overall"], "pass")
        st = {e["check"]: e["status"] for e in rep["checks"]}
        self.assertEqual({k for k, v in st.items() if v == "not applicable"}, {"V7", "V8", "V10"})
        v3 = next(e for e in rep["checks"] if e["check"] == "V3")["evidence"]
        self.assertEqual(v3["values_received_largest_region"], {"way1_enumeration": 68, "way2_neighbours": 68})
        self.assertIn(rep["checked_at_commit"][:7], (out / "README.md").read_text())
