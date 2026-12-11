"""Exercise the shared model/profile interface from an isolated process."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ModelInterface(unittest.TestCase):
    def cli(self, script, *args, ok=True):
        result = subprocess.run([sys.executable, "-ISB", str(ROOT / script), *map(str, args)],
                                capture_output=True, text=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_profile_round_trip(self):
        for model, resolution, tile, buffer, traffic, peak in (
            ("edsr_x2", "1080x1920", 112, 1024, 38970720, 993632),
            ("yolov8n", "320x320", 20, 1536, 1812800, 1175390),
            ("edsr_x2", "6x12", 4, 12, 84024, 11296),
            ("resnet50", "224x224", 1, 1024, 352232, 376751),
        ):
            with self.subTest(model=model, resolution=resolution), tempfile.TemporaryDirectory() as tmp:
                source, = (ROOT / "models").glob(f"*/{model}/model.json")
                directory = shutil.copytree(source.parent, Path(tmp) / "renamed")
                profile = Path(tmp) / "input.json"
                output = Path(tmp) / "analysis"
                self.cli("run_salf.py", "--model-dir", directory, "--resolution", resolution,
                         "--export-profile", profile)
                graph = json.loads(profile.read_bytes())
                self.assertEqual(graph["schema_version"], "salf-profile-v1")
                self.assertTrue(graph["dependencies"])
                self.cli("run_salf.py", "--model-dir", directory, "--profile", profile,
                         "--tile-h", tile, "--tile-w", tile, "--fm-buffer-kib", buffer,
                         "--out-dir", output)
                summary = json.loads((output / "summary.json").read_bytes())
                self.assertEqual(summary["stage4_activation_ema_B"], traffic)
                self.assertEqual(summary["stage4_peak_live_buffer_B"], peak)
                self.assertEqual(summary["stage4_peak_reserved_buffer_B"], peak)
                self.assertEqual(summary["fm_buffer_kib"], buffer)
                self.assertIn(f"{traffic:,} Byte/frame", self.cli("inspect_run.py", output).stdout)

    def test_edsr_rejects_unsupported_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for args, message in (
                (["--tile-w", 15], "even, square tile"),
                (["--profile", ROOT / "models/yolov8/yolov8n/profiles/yolov8n_320_320_fused.json"], "EDSR x2 profile"),
            ):
                result = self.cli("run_salf.py", "--model", "edsr_x2", "--out-dir", tmp, *args, ok=False)
                self.assertIn(message, result.stderr)

    def test_reused_directory_archives_prior_model_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.cli("run_salf.py", "--model", "yolov8n", "--resolution", "640x640",
                     "--tile-h", 20, "--tile-w", 20, "--out-dir", output)
            old_stage3 = (output / "stage3.json").read_bytes()
            (output / "notes.txt").write_text("keep")
            self.cli("run_salf.py", "--model", "edsr_x2", "--resolution", "1080x1920",
                     "--tile-h", 112, "--tile-w", 112, "--out-dir", output)
            self.assertFalse((output / "stage3.json").exists())
            self.assertFalse((output / "module_screening.json").exists())
            self.assertEqual((output / "notes.txt").read_text(), "keep")
            history, = (output / "run_history").iterdir()
            self.assertEqual((history / "stage3.json").read_bytes(), old_stage3)
            self.assertIn("serial segment upper bound): 1,013,286",
                          self.cli("inspect_run.py", history).stdout)
            self.assertIn("largest selected segment reservation): 993,632",
                          self.cli("inspect_run.py", output).stdout)

    def test_resnet50_endpoint_fusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for budget, traffic, peak in (
                (256, 753640, 186159), (512, 352232, 376751), (768, 352232, 376751),
                (1024, 352232, 376751), (1536, 151528, 1526623), (2048, 151528, 1526623),
                (4096, 151528, 1526623), (8192, 151528, 1526623),
            ):
                self.cli("run_salf.py", "--model", "resnet50", "--tile-h", 1, "--tile-w", 1,
                         "--fm-buffer-kib", budget, "--out-dir", output)
                summary = json.loads((output / "summary.json").read_bytes())
                self.assertEqual(summary["stage4_activation_ema_B"], traffic)
                self.assertEqual(summary["stage4_peak_reserved_buffer_B"], peak)
                if budget == 1024:
                    self.assertEqual([s["modules"] for s in summary["segments"]],
                                     [list(range(15)), list(range(15, 18))])
                    self.assertEqual([(s["d_ic"], s["d_ii"]) for s in summary["segments"]],
                                     [(0, 47), (0, 6)])
            for options, error in [
                (["--resolution", "320x320"], "224x224"),
                (["--tile-w", 3], "square tile"),
                (["--fm-buffer-kib", 1], "No complete ResNet50 partition"),
            ]:
                run = self.cli("run_salf.py", "--model", "resnet50", "--out-dir", output,
                               *options, ok=False)
                self.assertIn(error, run.stderr)

    def test_removed_fps_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model in ("yolov8n", "edsr_x2"):
                result = self.cli("run_salf.py", "--model", model, "--minimum-fps", 30,
                                  "--out-dir", tmp, ok=False)
                self.assertIn("unrecognized arguments: --minimum-fps", result.stderr)
