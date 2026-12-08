"""Verify the documented examples through the release CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReferenceRuns(unittest.TestCase):
    def test_documented_examples(self):
        cases = [
            (640, 20, 1024, 7752320, 1044992, 1719968),
            (640, 16, 1024, 8047360, 1031168, 1780154),
            (320, 20, 1536, 1812800, 1320990, 380231),
        ]
        for size, tile, buffer, ema, peak, cycles in cases:
            with self.subTest(size=size), tempfile.TemporaryDirectory() as directory:
                subprocess.run([
                    sys.executable, "-ISB", str(ROOT / "run_salf.py"),
                    "--model", "yolov8n",
                    "--resolution", f"{size}x{size}",
                    "--tile-h", str(tile), "--tile-w", str(tile),
                    "--fm-buffer-kb", str(buffer), "--out-dir", directory,
                ], check=True, cwd=directory)
                output = Path(directory)
                manifest = json.loads((output / "run_manifest.json").read_text())
                self.assertEqual(manifest["status"], "complete")
                summary = json.loads((output / "summary.json").read_text())
                self.assertEqual(summary["minimum_fps"], 0)
                self.assertEqual(summary["stage4_minimum_fps_policy"], "disabled")
                self.assertIs(summary["stage4_partition_search"]["minimum_fps_is_constraint"], False)
                self.assertEqual(summary["stage4_activation_ema_B"], ema)
                self.assertEqual(summary["stage4_peak_live_buffer_B"], peak)
                self.assertEqual(summary["stage4_total_cycles"], cycles)
                for key in ("stage4_plan_roundtrip_identical", "behavior_validation_pass",
                            "stage3_stage4_cost_reconciliation_pass", "stage4_minimum_fps_pass"):
                    self.assertIs(summary[key], True)
