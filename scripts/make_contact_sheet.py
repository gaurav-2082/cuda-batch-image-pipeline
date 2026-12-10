#!/usr/bin/env python3
"""Builds a PNG contact sheet from the PGM outputs of one run, one row per
image: grayscale | blur | edges | equalized. The PNG is small enough to
commit as proof of execution (the full-size PGM files are git-ignored).

Usage: python3 scripts/make_contact_sheet.py OUTPUT_DIR [MAX_ROWS]
"""

import os
import sys

STAGES = ("gray", "blur", "edges", "equalized")
CELL = 192  # Pixel size of each thumbnail.
LABEL_HEIGHT = 18


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    output_dir = sys.argv[1]
    max_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Pillow not installed: skipping contact sheet.")
        return 0

    image_dir = os.path.join(output_dir, "images")
    stems = sorted({f[: -len("_gray.pgm")] for f in os.listdir(image_dir)
                    if f.endswith("_gray.pgm")})[:max_rows]
    if not stems:
        print(f"No outputs in {image_dir}: skipping contact sheet.")
        return 0

    width = CELL * len(STAGES)
    height = LABEL_HEIGHT + len(stems) * (CELL + LABEL_HEIGHT)
    sheet = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(sheet)
    for column, stage in enumerate(STAGES):
        draw.text((column * CELL + 4, 3), stage, fill=0)
    for row, stem in enumerate(stems):
        top = LABEL_HEIGHT + row * (CELL + LABEL_HEIGHT)
        draw.text((4, top + 2), stem, fill=0)
        for column, stage in enumerate(STAGES):
            path = os.path.join(image_dir, f"{stem}_{stage}.pgm")
            with Image.open(path) as image:
                thumb = image.copy()
                thumb.thumbnail((CELL, CELL))
                sheet.paste(thumb, (column * CELL, top + LABEL_HEIGHT))
    target = os.path.join(output_dir, "contact_sheet.png")
    sheet.save(target)
    print(f"Contact sheet written to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
