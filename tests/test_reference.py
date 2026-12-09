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
            (640, 20, 1024, 7752320, 1013286),
            (640, 16, 1024, 8047360, 1031168),
            (320, 20, 1536, 1812800, 1175390),
        ]
        for size, tile, buffer, ema, peak in cases:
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
                self.assertEqual(summary["stage4_activation_ema_B"], ema)
                self.assertEqual(summary["stage4_peak_live_buffer_B"], peak)
                self.assertNotIn("hardware_config", manifest["configuration"])
                self.assertNotIn("stage4_total_cycles", summary)
                self.assertNotIn("stage4_fps", summary)
                events = json.loads((output / "stage4.json").read_text())
                self.assertEqual(sum(e["read_B"] + e["write_B"] for e in events), ema)
                self.assertEqual(max(e["reserved_B"] for e in events), peak)
                covered = [m for segment in summary["segments"] for m in segment["modules"]]
                self.assertEqual(covered, list(range(23)))
                if size == 640 and tile == 20:
                    options = json.loads((output / "stage2.json").read_text())
                    self.assertEqual(len(options), 203)
                    admitted = [r for r in options if r["peak_B"] <= buffer * 1024]
                    self.assertEqual(len(admitted), 188)
                    self.assertEqual([(s["candidate_id"], s["d_ic"]) for s in summary["segments"]],
                                     [("L3", 10), ("L10", 0), ("L12", 1), ("N0", 0),
                                      ("N1", 0), ("N2", 0), ("N3", 1), ("H0", 0)])
                    first = summary["segments"][0]
                    self.assertEqual((first["read_B"], first["write_B"], first["peak_B"]),
                                     (1729920, 409600, 1013286))
