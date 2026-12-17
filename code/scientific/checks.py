"""Run physical invariants, numerical regressions and reproducibility checks."""
import argparse
from pathlib import Path
import unittest

from .model import export_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parent/"results")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    export_json(args.out/"validation.json", {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "all_passed": result.wasSuccessful(),
        "purpose": "Conservation identities, root finding, legacy regression and file interfaces",
    })
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
