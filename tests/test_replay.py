"""Replay the published hardware observations without accessing a GPU."""

import json
import unittest
from pathlib import Path

from gpu_lease.scheduler import Request, Sample, decide


class RecordedRunTests(unittest.TestCase):
    def test_hardware_decisions(self):
        root = Path(__file__).resolve().parents[1] / "evidence"
        run = json.loads((root / "gpu.json").read_text(encoding="utf8"))
        self.assertEqual(run["child"]["checksum"], run["child"]["matrix_side"] ** 3)
        self.assertEqual(run["child"]["mask_count"], 1)
        active = set()
        for phase in ("admission", "competing_plan", "after_exit"):
            report = run[phase]
            frames = []
            for i in range(3):
                frame = {}
                for dev in report["devices"]:
                    # Device UUIDs are private. Use stable aliases for this single-host trace.
                    key = f"GPU-alias-{dev['index']}"
                    frame[key] = Sample(
                        dev["index"],
                        dev["name"],
                        key,
                        dev["free_mib"][i],
                        dev["utilization_pct"][i],
                    )
                frames.append(frame)
            decision, chosen = decide(frames, Request(**report["requested"]), active)
            self.assertEqual(decision, report)
            if phase == "admission":
                active.update(chosen)
            elif phase == "competing_plan":
                self.assertFalse(set(chosen) & active)
                active.clear()
