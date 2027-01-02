# Traffic per prediction step, as two amounts

`first-comparison.json` is written by `scripts/traffic.py` (issue #98). For every arm of the first comparison (design
record [docs/design/2026-12-11-first-comparison.md](../../docs/design/2026-12-11-first-comparison.md)), on heat and
waves, at the 128 x 128 grid with 16 x 16 regions and one sensor per 8 x 8 points (256 sensors), it gives:

- **divided**: `raw_sensor + interface + summary`, for the arms split over regions (one region per simulated device).
  - `raw_sensor` is 0: each sensor is read by its own region's device.
  - `interface` is the border values all regions receive from their neighbours. With the 3 x 3 neighbourhood, this
    includes the diagonal corner values (#92).
  - `summary` is one region mean per time level sent to the global model and one correction sent back, per region.
    Only A3 and A4g have one.
- **gathered on one device**: every sensor reading sent to one device each step, with the same model and processing run
  there. This is a computed figure: nothing is sent.

Values are 64-bit floating point, 8 bytes each. These are counts computed from the layout, not measurements. For A4 and
A4g the interface is counted as if every region were learned. That is an upper bound, because a classical region needs
only its side borders. A1, A6 and R run on one device, so only the gathered amount applies to them. A6 split one token
per device is hypothesis H3a's separate figure and is not computed here.

Written by an AI assistant (Claude Code).
