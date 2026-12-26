"""#73: the files handed to Dyne reproduce stokes's one-step output bit for bit. Written by an AI assistant."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stokes import handoff, protocol


class HandoffTests(unittest.TestCase):
    def test_the_files_alone_reproduce_the_output_bit_for_bit(self):
        cfg = protocol.CONFIGS["ci"]
        for kind in ("heat", "wave"):
            with tempfile.TemporaryDirectory() as tmp:
                state, out = Path(tmp) / "state", Path(tmp) / "out"
                protocol.run("A2", kind, cfg, state_dir=str(state))
                man = handoff.write(str(state), str(out), step=cfg.starts[0])
                again, written = handoff.read_and_step(str(out))
                self.assertTrue(np.array_equal(again, written), kind)
                self.assertEqual(written.shape, (cfg.n, cfg.n))
                self.assertEqual(man["levels"], 1 if kind == "heat" else 2)
                self.assertEqual(set(man["sha256"]), {p.name for p in out.iterdir()} - {"manifest.json"})

    def test_a_changed_file_is_refused(self):
        cfg = protocol.CONFIGS["ci"]
        with tempfile.TemporaryDirectory() as tmp:
            state, out = Path(tmp) / "state", Path(tmp) / "out"
            protocol.run("A2", "heat", cfg, state_dir=str(state))
            handoff.write(str(state), str(out))
            b = bytearray((out / "output.f64").read_bytes())
            b[0] ^= 1
            (out / "output.f64").write_bytes(bytes(b))
            with self.assertRaises(ValueError):
                handoff.read_and_step(str(out))



class CommittedHandoffTests(unittest.TestCase):
    def test_the_committed_a2_heat_files_reproduce_their_output(self):
        out = Path(__file__).resolve().parent.parent / "results" / "a2-heat-handoff"
        man = json.loads((out / "manifest.json").read_text())
        self.assertTrue(man["stokes_worktree_clean"])
        self.assertEqual((man["arm"], man["field"], man["config"], man["seed"]), ("A2", "heat", "full", 0))
        again, written = handoff.read_and_step(str(out))  # also checks every hash
        if sys.platform.startswith("linux"):  # written on Linux with one BLAS thread: bit for bit there
            self.assertTrue(np.array_equal(again, written))
        else:  # another BLAS can change the last bits of the products; the tolerance fixed for Dyne's check
            np.testing.assert_allclose(again, written, rtol=1e-12, atol=1e-12 * np.abs(written).max())

    def test_the_committed_scales_are_fitted_not_unit(self):
        # The files of 52dd1e4 carried unit scales (#82); the rewritten files carry the run's fitted scales (#88).
        out = Path(__file__).resolve().parent.parent / "results" / "a2-heat-handoff"
        scales = json.loads((out / "a2-heat.dynm.json").read_text())
        self.assertEqual(len(scales["scale_in"]), 10)
        self.assertNotEqual(scales["scale_out"], 1.0)
        self.assertTrue(all(v != 1.0 for v in scales["scale_in"]))

    def test_the_form_text_matches_the_zero_gradient_halo(self):
        # #77: the halo is a mirror about the edge point (u[-1] = u[1]), as the code does, not a copy of the edge point
        from stokes import models
        from stokes.stencils import ZERO_GRAD, Face
        m = models.SwarmA2.create([Face(ZERO_GRAD)] * 4)
        u = np.arange(20.0).reshape(4, 5)
        p = m._pad(u)
        self.assertTrue(np.array_equal(p[1:-1, 0], u[:, 1]))  # west halo = column 1, one in from the edge point
        self.assertTrue(np.array_equal(p[0, 1:-1], u[1, :]))  # south halo = row 1
        self.assertIn("mirror about the edge point", handoff.FORM)
        out = Path(__file__).resolve().parent.parent / "results" / "a2-heat-handoff"
        self.assertIn("mirror about the edge point", json.loads((out / "manifest.json").read_text())["form"])


class CommittedA1RecordTests(unittest.TestCase):
    def test_the_full_a1_heat_record_and_its_commits(self):
        out = Path(__file__).resolve().parent.parent / "results" / "a1-heat-full"
        rec = json.loads((out / "record.json").read_text())
        self.assertEqual((rec["arm"], rec["field"], rec["config"]["name"]), ("A1", "heat", "full"))
        self.assertEqual((len(rec["trials"]), len(rec["seeds"])), (32, 5))
        self.assertTrue(rec["status"].startswith("not a result"))
        readme = (out / "README.md").read_text()
        for commit in ("52dd1e4", "b6eac37", "69e7f8b", rec["machine"]["stokes_commit"][:7]):
            self.assertIn(commit, readme)


class CommittedRecordTests(unittest.TestCase):
    def test_the_full_a2_heat_record_and_its_commits(self):
        out = Path(__file__).resolve().parent.parent / "results" / "a2-heat-full"
        rec = json.loads((out / "record.json").read_text())
        self.assertEqual((rec["arm"], rec["field"], rec["config"]["name"]), ("A2", "heat", "full"))
        self.assertEqual((len(rec["trials"]), len(rec["seeds"])), (8, 5))
        self.assertTrue(rec["status"].startswith("not a result"))
        readme = (out / "README.md").read_text()
        for commit in ("2fe00a5", "8c8aa6e", "acdd8fd", rec["machine"]["stokes_commit"][:7], "f407ec6", "4bf6aac",
                       rec["reevaluated"]["stokes_commit"][:7]):
            self.assertIn(commit, readme)
        self.assertIn("fitted scales", rec["reevaluated"]["reason"])
        self.assertEqual(rec["counts"]["largest_edge_values_received"], 68)  # with the 4 diagonal points (#92)
        self.assertEqual(rec["counts_corrected"]["was"], 64)


if __name__ == "__main__":
    unittest.main()
