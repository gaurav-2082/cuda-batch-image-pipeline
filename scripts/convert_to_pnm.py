#!/usr/bin/env python3
"""Converts every TIFF (or PNG/JPEG/BMP) image below SRC_DIR to binary PGM
(grayscale) or PPM (colour) files in DST_DIR, the formats read by
bin/image_pipeline.

Usage: python3 scripts/convert_to_pnm.py SRC_DIR DST_DIR
"""

import os
import subprocess
import sys

EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def import_pillow():
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        print("Pillow not found, installing it for this user...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--user", "pillow"])
        import site
        site.addsitedir(site.getusersitepackages())
    from PIL import Image
    return Image


def to_8bit(image):
    """Returns an 8-bit 'L' or 'RGB' version of `image`."""
    if image.mode in ("L", "RGB"):
        return image
    if image.mode.startswith("I") or image.mode == "F":
        # 16/32-bit or float data: stretch the value range to 0..255.
        image = image.convert("F")
        lo, hi = image.getextrema()
        scale = 255.0 / (hi - lo) if hi > lo else 0.0
        return image.point(lambda v: (v - lo) * scale).convert("L")
    if image.mode in ("1", "LA"):
        return image.convert("L")
    rgb = image.convert("RGB")
    return rgb.convert("L") if _is_gray(rgb) else rgb


def _is_gray(rgb_image):
    """True if all three channels of an RGB image are identical."""
    from PIL import ImageChops
    red, green, blue = rgb_image.split()
    return (ImageChops.difference(red, green).getbbox() is None and
            ImageChops.difference(green, blue).getbbox() is None)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    src_dir, dst_dir = sys.argv[1], sys.argv[2]
    pil = import_pillow()
    os.makedirs(dst_dir, exist_ok=True)

    converted = 0
    skipped = 0
    for root, _, files in os.walk(src_dir):
        for name in sorted(files):
            if not name.lower().endswith(EXTENSIONS):
                continue
            path = os.path.join(root, name)
            volume = os.path.relpath(root, src_dir).split(os.sep)[0]
            stem = os.path.splitext(name)[0].replace(".", "_")
            prefix = "" if volume == "." else volume + "_"
            try:
                with pil.open(path) as image:
                    image = to_8bit(image)
                    extension = ".pgm" if image.mode == "L" else ".ppm"
                    image.save(os.path.join(dst_dir, prefix + stem + extension))
                    converted += 1
            except (OSError, ValueError) as error:
                print(f"skipping {path}: {error}")
                skipped += 1
    print(f"Converted {converted} images to {dst_dir} (skipped {skipped}).")
    return 0 if converted > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
