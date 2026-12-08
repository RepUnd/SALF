"""Exercise graph cuts and a user-owned third model through the public CLI."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Stage1Models(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "third_model"
        shutil.copytree(ROOT / "models/example_residual", self.model)
        self.output = self.root / "run"

    def cli(self, *args, ok=True):
        run = subprocess.run([sys.executable, "-ISB", str(ROOT / "run_salf.py"), *map(str, args)],
                             cwd=self.root, capture_output=True, text=True)
        if ok:
            self.assertEqual(run.returncode, 0, run.stderr)
        else:
            self.assertNotEqual(run.returncode, 0)
        return run

    def local(self, *args, ok=True):
        return self.cli("--model-dir", self.model, "--tile-h", 8, "--tile-w", 8,
                        "--fm-buffer-kb", 2, "--out-dir", self.output, *args, ok=ok)

    def read(self, name):
        return json.loads((self.output / name).read_bytes())

    def test_local_model_and_export(self):
        source = self.root / "export.json"
        self.cli("--model-dir", self.model, "--resolution", "32x48", "--export-profile", source)
        self.local("--profile", source)
        summary = self.read("summary.json")
        self.assertEqual((summary["stage4_activation_ema_B"], summary["stage4_peak_live_buffer_B"]),
                         (16896, 1728))
        report = self.read("stage1.json")
        cuts = {r["candidate_id"]: r for r in report["candidates"]}
        self.assertEqual(cuts["activation..sum"]["inputs"], ["stem:0"])
        self.assertEqual(cuts["stem..activation"]["outputs"], ["stem:0", "activation:0"])
        subprocess.run([sys.executable, "-ISB", str(ROOT / "inspect_run.py"), str(self.output)],
                       check=True, capture_output=True)
        file = self.model / "model.json"
        spec = json.loads(file.read_bytes())
        spec["atomic_groups"] = [["activation", "sum"]]
        file.write_text(json.dumps(spec))
        self.local("--resolution", "32x48")
        self.assertTrue(any("cuts atomic group" in r["reason"] for r in self.read("stage1.json")["rejections"]))

    def test_missing_rules_and_local_adapter(self):
        file = self.model / "model.json"
        file.write_text(file.read_text().replace("ReLU", "Clamp"))
        self.assertIn("activation (Clamp)", self.local("--resolution", "32x48", ok=False).stderr)
        self.assertEqual(self.read("stage1.json")["status"], "unsupported")
        adapter = self.model / "adapter.py"
        example = (self.model / "README.md").read_text(encoding="utf-8").split("```python\n")[1].split("```")[0]
        adapter.write_text(example.split("def cost_segment")[0])
        self.assertIn("Stage 2 unsupported", self.local("--resolution", "32x48", ok=False).stderr)
        adapter.write_text(example)
        self.local("--resolution", "32x48")
        self.assertEqual(len(self.read("summary.json")["segments"]), 3)
        spec = json.loads(file.read_bytes())
        spec["modules"][0]["inputs"] = ["sum"]
        file.write_text(json.dumps(spec))
        self.assertIn("Stage 1 invalid", self.local("--resolution", "32x48", ok=False).stderr)

    def test_edsr_intervals_and_skip_boundary(self):
        self.cli("--model", "edsr_x2", "--resolution", "1080x1920", "--tile-h", 112,
                 "--tile-w", 112, "--out-dir", self.output)
        cuts = {r["candidate_id"]: r for r in self.read("stage1.json")["candidates"]}
        self.assertEqual(set(cuts), {f"M{i}..M{j}" for i in range(1, 22) for j in range(i, 22)})
        self.assertEqual(cuts["M1..M2"]["outputs"], ["M1:0", "M2:0"])
        self.assertIn("M1:0", cuts["M18..M19"]["inputs"])
