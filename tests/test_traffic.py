"""Tests of the traffic as two amounts (stokes/traffic.py, issue #98). Written by an AI assistant (Claude Code)."""

import importlib.util
import json
import unittest
from pathlib import Path

from stokes import counting, data, protocol, traffic

ROOT = Path(__file__).resolve().parent.parent


class TwoAmountsTests(unittest.TestCase):
    def test_interface_equals_the_enumeration_of_points(self):
        lay = counting.Layout(128, 16, 1, corners=True)
        enum = sum(lay.values_received_by_enumeration(j, i) for j in range(8) for i in range(8))
        t = traffic.two_amounts("A2", 128, 16, 1, 256)
        self.assertEqual(t["divided"]["interface"]["values"], enum)
        self.assertEqual(t["divided"]["raw_sensor"]["values"], 0)
        self.assertEqual(t["divided"]["total"]["bytes"], 8 * enum)

    def test_agrees_with_the_committed_records(self):
        a1 = json.loads((ROOT / "results" / "a1-heat-full" / "record.json").read_text())
        a2 = json.loads((ROOT / "results" / "a2-heat-full" / "record.json").read_text())
        cfg = protocol.CONFIGS["full"]
        sensors = len(data.sensors(cfg.n, cfg.sensor_spacing, cfg.master_seed))
        t1 = traffic.two_amounts("A1", cfg.n, cfg.region, 1, sensors)
        self.assertEqual(t1["gathered_on_one_device"]["total"]["values"], a1["counts"]["values_to_central"])
        self.assertIsNone(t1["divided"])
        t2 = traffic.two_amounts("A2", cfg.n, cfg.region, 1, sensors)
        self.assertEqual(t2["divided"]["largest_region_receives"]["values"],
                         a2["counts"]["largest_edge_values_received"])

    def test_the_global_model_adds_its_summary_and_correction(self):
        for levels in (1, 2):
            a2 = traffic.two_amounts("A2", 128, 16, levels, 256)["divided"]
            a3 = traffic.two_amounts("A3", 128, 16, levels, 256)["divided"]
            self.assertEqual(a3["summary"]["values"], (levels + 1) * 64)
            self.assertEqual(a3["total"]["values"], a2["total"]["values"] + (levels + 1) * 64)
            self.assertEqual(a3["largest_region_receives"]["values"], 69)

    def test_the_committed_report_is_current(self):
        spec = importlib.util.spec_from_file_location("traffic_script", ROOT / "scripts" / "traffic.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        committed = json.loads((ROOT / "results" / "traffic" / "first-comparison.json").read_text())
        self.assertEqual(committed, json.loads(json.dumps(mod.report())))


if __name__ == "__main__":
    unittest.main()
