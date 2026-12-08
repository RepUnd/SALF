"""Exercise output ownership and recovery across independent processes."""
import multiprocessing
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CNN/Experiment/Demand_Model"))
from salf.run_state import tracked_run


@tracked_run
def publish(out_dir):
    return {"summary": {}}


@tracked_run
def hold(out_dir):
    (Path(out_dir) / "ready").touch()
    time.sleep(60)


class RunLockTests(unittest.TestCase):
    def test_competing_writer_and_abrupt_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = multiprocessing.get_context("spawn").Process(target=hold, args=(root,))
            process.start()
            try:
                deadline = time.monotonic() + 10
                while process.is_alive() and not (root / "ready").exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue((root / "ready").exists())
                manifest = (root / "run_manifest.json").read_bytes()
                with self.assertRaisesRegex(RuntimeError, "Another pipeline run owns"):
                    publish(root)
                self.assertEqual((root / "run_manifest.json").read_bytes(), manifest)
            finally:
                process.terminate()
                process.join(10)
            publish(root)
            publish(root)
