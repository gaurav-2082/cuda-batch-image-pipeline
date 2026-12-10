#!/usr/bin/env python3
"""Writes small edge-case PGM/PPM images used by `make test`: sizes that are
not multiples of the 16x16 tile, 1-pixel-wide images, constant images (zero
denominator in histogram equalization), a header with a comment and a
maximum value other than 255. Uses only the Python standard library.

Usage: python3 scripts/make_test_images.py DST_DIR
"""

import os
import random
import sys


def write_pnm(path, width, height, channels, pixel, max_value=255,
              comment=False):
    header = b"P6\n" if channels == 3 else b"P5\n"
    if comment:
        header += b"# edge-case test image\n"
    header += f"{width} {height}\n{max_value}\n".encode()
    data = bytes(pixel(i) for i in range(width * height * channels))
    with open(path, "wb") as out:
        out.write(header + data)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    dst = sys.argv[1]
    os.makedirs(dst, exist_ok=True)
    rng = random.Random(7)
    noise = lambda i: rng.randint(0, 255)  # noqa: E731
    cases = [
        ("rgb_37x29.ppm", 37, 29, 3, noise, 255, False),
        ("gray_1x1.pgm", 1, 1, 1, noise, 255, False),
        ("gray_17x1.pgm", 17, 1, 1, noise, 255, False),
        ("rgb_1x50.ppm", 1, 50, 3, noise, 255, False),
        ("gray_16x16.pgm", 16, 16, 1, noise, 255, False),
        ("gray_33x17_max15.pgm", 33, 17, 1, lambda i: rng.randint(0, 15),
         15, True),
        ("constant_20x20.pgm", 20, 20, 1, lambda i: 128, 255, False),
        ("two_level_40x9.pgm", 40, 9, 1,
         lambda i: 30 if (i % 40) < 20 else 220, 255, False),
        ("white_19x23.ppm", 19, 23, 3, lambda i: 255, 255, False),
        ("gray_1000x7.pgm", 1000, 7, 1, noise, 255, False),
    ]
    for name, width, height, channels, pixel, max_value, comment in cases:
        write_pnm(os.path.join(dst, name), width, height, channels, pixel,
                  max_value, comment)
    print(f"Wrote {len(cases)} test images to {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
