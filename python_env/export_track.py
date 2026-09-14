"""Bakes track.png into the binary occupancy grid the C++ engine reads.

Dark pixels are walls, matching the threshold the original pygame prototype
used for collision. Re-run this whenever track.png changes.
"""

import struct
import sys

import pygame

from common import TRACK_IMAGE, TRACK_MASK

MAGIC = b"NNTM"
DARK_THRESHOLD = 20  # a channel below this counts as wall


def export(image_path=TRACK_IMAGE, mask_path=TRACK_MASK):
    # Never call pygame.quit() here: callers like the browser and the editor
    # invoke this while their own window is open, and quitting would destroy it.
    pygame.init()
    try:
        surface = pygame.image.load(str(image_path))
    except pygame.error as exc:
        raise SystemExit(f"Could not load {image_path}: {exc}") from exc

    width, height = surface.get_size()
    to_bytes = getattr(pygame.image, "tobytes", pygame.image.tostring)
    rgb = to_bytes(surface, "RGB")

    # Map each channel byte to 1 when it is dark, then AND the RGB triples so a
    # pixel is wall only if all three channels are dark.
    dark = bytes(1 if v < DARK_THRESHOLD else 0 for v in range(256))
    flags = rgb.translate(dark)
    wall = bytes(flags[i] & flags[i + 1] & flags[i + 2] for i in range(0, len(flags), 3))

    with open(mask_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<ii", width, height))
        f.write(wall)

    print(f"Wrote {mask_path} ({width}x{height}, {sum(wall)} wall pixels)")
    return mask_path


if __name__ == "__main__":
    export()
    pygame.quit()
    sys.exit(0)
