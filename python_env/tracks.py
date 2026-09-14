"""The track library: named circuits plus a pointer to the active one.

A track is three files that travel together - the PNG, the spawn/gate data and
the baked occupancy grid. `original` is the hand-drawn track at the repo root;
everything else lives in python_env/tracks/.

Nothing here ever overwrites another track. Choosing what to train on writes a
name into tracks/active.txt, it does not copy files around.
"""

from collections import namedtuple

import pygame

import common
import export_track

LIBRARY = common.HERE / "tracks"
ACTIVE_FILE = LIBRARY / "active.txt"
ORIGINAL = "original"

TrackFiles = namedtuple("TrackFiles", "name png data mask")


def bundle(name):
    if name == ORIGINAL:
        return TrackFiles(ORIGINAL, common.TRACK_IMAGE, common.TRACK_DATA, common.TRACK_MASK)
    return TrackFiles(name,
                      LIBRARY / f"{name}.png",
                      LIBRARY / f"{name}_data.txt",
                      LIBRARY / f"{name}_mask.bin")


def exists(name):
    files = bundle(name)
    return files.png.exists() and files.data.exists()


def list_tracks():
    """Every usable track, `original` first then the library alphabetically."""
    found = []
    if exists(ORIGINAL):
        found.append(bundle(ORIGINAL))
    if LIBRARY.is_dir():
        for png in sorted(LIBRARY.glob("*.png")):
            if png.stem != ORIGINAL and exists(png.stem):
                found.append(bundle(png.stem))
    return found


def ensure_mask(files):
    """Bakes the occupancy grid if it is missing or older than the PNG."""
    if not files.mask.exists() or files.mask.stat().st_mtime < files.png.stat().st_mtime:
        export_track.export(files.png, files.mask)
    return files


def resolve(name=None):
    name = name or get_active()
    if not exists(name):
        available = ", ".join(t.name for t in list_tracks()) or "none"
        raise SystemExit(f"No track named '{name}'. Available: {available}")
    return ensure_mask(bundle(name))


def get_active():
    if ACTIVE_FILE.exists():
        name = ACTIVE_FILE.read_text().strip()
        if name and exists(name):
            return name
    return ORIGINAL


def set_active(name):
    if not exists(name):
        raise SystemExit(f"Cannot activate '{name}': it is not in the library")
    LIBRARY.mkdir(exist_ok=True)
    ACTIVE_FILE.write_text(name)


def write_data(path, spawn, gates):
    with open(path, "w") as f:
        f.write(f"{int(round(spawn[0]))},{int(round(spawn[1]))}\n")
        for a, b in gates:
            f.write(f"{int(round(a[0]))},{int(round(a[1]))}|"
                    f"{int(round(b[0]))},{int(round(b[1]))}\n")


def read_data(path):
    """Returns (spawn, gates) from a track data file."""
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    spawn = tuple(float(v) for v in lines[0].split(","))
    gates = []
    for line in lines[1:]:
        if "|" not in line:
            continue
        a_s, b_s = line.split("|")
        gates.append((tuple(float(v) for v in a_s.split(",")),
                      tuple(float(v) for v in b_s.split(","))))
    return spawn, gates


def save(name, surface, spawn, gates):
    """Writes a generated circuit into the library and bakes its mask."""
    if name == ORIGINAL:
        raise SystemExit("'original' is the hand-drawn track and cannot be overwritten")
    LIBRARY.mkdir(exist_ok=True)
    files = bundle(name)
    pygame.image.save(surface, str(files.png))
    write_data(files.data, spawn, gates)
    export_track.export(files.png, files.mask)
    return files


def delete(name):
    if name == ORIGINAL:
        raise SystemExit("'original' is the hand-drawn track and cannot be deleted")
    files = bundle(name)
    for path in (files.png, files.data, files.mask):
        if path.exists():
            path.unlink()
    if get_active() == name and ACTIVE_FILE.exists():
        ACTIVE_FILE.unlink()
