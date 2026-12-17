"""Regression checks for explicit output paths and import side effects."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def test_modules_import_without_creating_files(self):
        with tempfile.TemporaryDirectory() as working:
            env = {**os.environ, "PYTHONPATH": str(ROOT)}
            subprocess.run(
                [sys.executable, "-c",
                 "import scientific.model, scientific.optics, scientific.run_study, scientific.inverse_requirements"],
                cwd=working, env=env, check=True, capture_output=True,
            )
            self.assertEqual(list(Path(working).iterdir()), [])

    def test_conversion_output_in_requested_directory_from_other_cwd(self):
        with tempfile.TemporaryDirectory() as working:
            out = Path(working) / "requested"
            env = {**os.environ, "PYTHONPATH": str(ROOT)}
            subprocess.run(
                [sys.executable, "-m", "scientific.model",
                 "--config", str(ROOT.parent/"rawdata/configs/baseline_565.json"),
                 "--years", "0", "--out", str(out)],
                cwd=working, env=env, check=True, capture_output=True,
            )
            self.assertEqual([item.name for item in Path(working).iterdir()], ["requested"])
            self.assertTrue((out/"parameters_used.json").exists())
            self.assertTrue((out/"design.json").exists())
            self.assertTrue((out/"lifetime.csv").exists())


if __name__ == "__main__":
    unittest.main()
