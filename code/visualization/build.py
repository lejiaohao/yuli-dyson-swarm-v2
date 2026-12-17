"""Build the offline 3D review bundle from the repository root."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# Support both `python -m visualization.build` from code/ and `python code/visualization/build.py` from the repository root.
ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT.parent))

from visualization.package_geometry import ASSETS, BUILD, assemble_viewer, export_geometry


def render_images(blender, samples, output):
    executable = shutil.which(blender)
    if executable is None:
        raise FileNotFoundError(f"Blender executable not found: {blender}")
    render_directory = BUILD / "renders"
    render_directory.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("near", "main", "near-final.png", "2100", "1400"),
        ("near", "detail", "near-detail-final.png", "1300", "900"),
        ("far", "main", "far-final.png", "1500", "1100"),
    ]
    for scene, angle, name, width, height in jobs:
        subprocess.run(
            [
                executable, "--background", "--factory-startup",
                "--python", str(ROOT / "render_model.py"), "--",
                scene, angle, str(render_directory / name),
                width, height, str(samples),
            ],
            check=True,
        )
    from visualization.plate import make_plate

    make_plate(render_directory, output / "Yuli_Model_Atlas.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSETS, help="Output directory")
    parser.add_argument("--check", action="store_true", help="Validate exported meshes and rays")
    parser.add_argument("--render", action="store_true", help="Also render the atlas with Blender")
    parser.add_argument("--blender", default="blender", help="Blender executable name or path")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples per pixel")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    compressed = export_geometry(output)
    assemble_viewer(compressed, output)
    if args.check:
        from visualization.validate import check_bundle

        check_bundle(output)
    if args.render:
        render_images(args.blender, args.samples, output)


if __name__ == "__main__":
    main()
