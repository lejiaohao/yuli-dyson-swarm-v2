"""Compose the code-rendered atlas; fonts are local, with optional environment overrides."""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent


def font_path(role):
    env_name = "YULI_FONT_" + role.upper()
    override = os.environ.get(env_name)
    candidates = {
        "regular": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ],
        "bold": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ],
        "serif": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "C:/Windows/Fonts/georgia.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
        ],
        "mono": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ],
    }
    for name in ([override] if override else []) + candidates[role]:
        path = Path(name)
        if path.is_file():
            return path
    if role != "regular":
        return font_path("regular")
    raise FileNotFoundError(
        "Install DejaVu Sans or set YULI_FONT_REGULAR to a local font file."
    )


def make_plate(render_directory, output):
    render_directory = Path(render_directory)
    output = Path(output)
    fonts = {role: font_path(role) for role in ("regular", "bold", "serif", "mono")}
    width, height = 2240, 1300
    y, x = np.mgrid[:height, :width]
    halo = np.exp(-((x - 850) / 920) ** 2 - ((y - 520) / 650) ** 2)
    background = np.stack(
        [12 + 14 * halo, 21 + 18 * halo, 27 + 18 * halo], axis=2
    ).astype("uint8")
    board = Image.fromarray(background).convert("RGBA")
    draw = ImageDraw.Draw(board)

    def text(x, y, words, size=30, color="#e9eae6", face="regular"):
        path = fonts[face]
        font = ImageFont.truetype(str(path), size)
        draw.text((x, y), words, font=font, fill=color, anchor="lt")

    def rule(x1, y1, x2, y2):
        draw.line((x1, y1, x2, y2), fill="#49575b", width=1)

    def picture(name, rectangle, crop=False):
        image = Image.open(render_directory / name).convert("RGBA")
        if not crop:
            image = image.crop(image.getchannel("A").getbbox())
        left, top, right, bottom = rectangle
        if crop:
            aspect = (right - left) / (bottom - top)
            original_width, original_height = image.size
            if original_width / original_height > aspect:
                extra = (original_width - original_height * aspect) / 2
                image = image.crop((round(extra), 0, round(original_width - extra), original_height))
            else:
                extra = (original_height - original_width / aspect) / 2
                image = image.crop((0, round(extra), original_width, round(original_height - extra)))
        image.thumbnail((right - left, bottom - top), getattr(Image, "Resampling", Image).LANCZOS)
        board.alpha_composite(
            image,
            (left + (right - left - image.width) // 2, top + (bottom - top - image.height) // 2),
        )

    text(69, 46, "Yuli Dyson Swarm", 76, face="serif")
    text(860, 78, "Reflectors and converters", 43, "#cbd6d5")
    text(1780, 62, "YULI  /  OPTICAL SYSTEMS", 25, "#a5b7bb", "mono")
    text(1780, 107, "v2   Engineering atlas", 26, "#e9c38b")
    rule(70, 170, 2170, 170)
    text(72, 208, "Inner reflector assembly", 39, face="bold")
    text(72, 269, "0.05 au", 27, "#e9c38b", "mono")
    text(266, 268, "Four mirror arrays share a central service truss", 26, "#c5ced0")
    rule(1535, 191, 1535, 1191)
    picture("near-final.png", (51, 323, 1503, 1060))
    rule(70, 1102, 1494, 1102)
    for x, number, label in [
        (73, "454 × 258 km", "Assembly footprint"),
        (576, "256", "Mirror slats"),
        (940, "60°", "Chief-ray deflection"),
    ]:
        text(x, 1134, number, 40, "#e0c394", "mono")
        text(x, 1201, label, 26, "#b6c7c9")
    text(1584, 210, "Rear of mirror array", 36, face="bold")
    picture("near-detail-final.png", (1560, 271, 2172, 606), crop=True)
    text(1584, 635, "Truss, thermal links and coolant lines", 24, "#b6c7c9")
    rule(1582, 705, 2170, 705)
    text(1584, 742, "Converter at field edge", 35, face="bold")
    picture("far-final.png", (1582, 801, 2168, 1108))
    text(1584, 1138, "1 au  ·  100 km receiver pitch", 26, "#e5c38b")
    text(1584, 1190, "Two-sided radiator area ≈ 68,600 km²", 23, "#b6c7c9")
    rule(70, 1264, 2170, 1264)
    output.parent.mkdir(parents=True, exist_ok=True)
    board.convert("RGB").save(output, quality=94, subsampling=0, optimize=True)
    print(f"Model atlas: {output.name}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, default=ROOT / "build" / "renders")
    parser.add_argument("--output", type=Path, default=ROOT.parents[1] / "results" / "visualization" / "Yuli_Model_Atlas.jpg")
    args = parser.parse_args()
    make_plate(args.renders, args.output)


if __name__ == "__main__":
    main()
