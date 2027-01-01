"""Traffic per prediction step as two amounts (pena-meta decisions/2027-01-01-work-until-2027-01-04.md; issue #98).

- **divided**: the arm split over its regions, one region per (simulated) device:
  `raw_sensor + interface + summary`. `raw_sensor` is 0 because each sensor is read by the device of its own region
  (nudging is local). `interface` is the border values all regions receive from their neighbours in one step
  (design record, measure 5; with the 4 diagonal corner values for a 3 x 3 neighbourhood, #92). `summary` is the
  values sent to the global model and its corrections sent back (A3 and A4g only).
- **gathered on one device**: the same model, with the same processing, run on one device that receives every sensor
  reading each step. This is a computed figure; nothing is sent.

Values are 64-bit floating point (8 bytes), as everywhere in stokes. Central arms (A1, A6) and the reference (R) run
on one device, so only the gathered amount applies to them. Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

from .counting import Layout

BYTES_PER_VALUE = 8
NUMBER_FORMAT = "IEEE 754 binary64 (8 bytes per value)"

# Arms split over regions, and whether their regions exchange the 3 x 3 neighbourhood's diagonal corners.
SPLIT_ARMS = {"A2": True, "A3": True, "A4": True, "A4g": True, "A5": True}
GLOBAL_MODEL_ARMS = ("A3", "A4g")
ONE_DEVICE_ARMS = ("A1", "A6", "R")


def _amount(values: int) -> dict:
    return {"values": values, "bytes": values * BYTES_PER_VALUE}


def two_amounts(arm: str, n: int, s: int, levels: int, sensors: int) -> dict:
    """Both amounts for one arm on an n x n grid with regions of side s, `levels` time levels (1 heat, 2 waves) and
    `sensors` sensor points."""
    gathered = {"sensor_readings": _amount(sensors), "total": _amount(sensors)}
    out = {"arm": arm, "number_format": NUMBER_FORMAT, "per": "prediction step",
           "gathered_on_one_device": gathered,
           "gathered_note": "computed, never sent: the same model and processing on one device that receives every "
                            "sensor reading each step"}
    if arm in ONE_DEVICE_ARMS:
        out["divided"] = None
        out["divided_note"] = "not split over regions: runs on one device"
        return out
    if arm not in SPLIT_ARMS:
        raise ValueError(f"unknown arm {arm}")
    lay = Layout(n, s, 1, corners=SPLIT_ARMS[arm])
    regions = lay.per_side ** 2
    interface = lay.total_values()
    summary = (levels * regions + regions) if arm in GLOBAL_MODEL_ARMS else 0
    out["divided"] = {"raw_sensor": _amount(0), "interface": _amount(interface), "summary": _amount(summary),
                      "total": _amount(interface + summary),
                      "largest_region_receives": _amount(lay.largest_region_values()
                                                         + (1 if arm in GLOBAL_MODEL_ARMS else 0))}
    out["divided_note"] = ("summary: one region mean per time level to the global model and one correction back, "
                           "per region" if arm in GLOBAL_MODEL_ARMS else "no global model: no summary")
    if arm in ("A4", "A4g"):
        out["divided_note"] += ("; interface counted as if every region were learned (an upper bound: a classical "
                                "region needs only its 4 side borders)")
    return out
