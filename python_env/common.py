"""Shared paths, engine loading and configuration for the pygame front-ends.

Every script goes through here so the car physics and network topology stay
identical between training, watching and replay. A genome saved by one script
is only loadable by another if the configs match.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

TRACK_IMAGE = HERE / "track.png"
TRACK_MASK = HERE / "track_mask.bin"
TRACK_DATA = HERE / "track_data.txt"
BEST_GENOME = HERE / "best.nn"

_BUILD_DIRS = [
    REPO / "build" / "Release",
    REPO / "build" / "Debug",
    REPO / "build",
]


def load_engine():
    """Imports the compiled nn_engine module, searching the usual build dirs."""
    for path in _BUILD_DIRS:
        if path.is_dir():
            sys.path.insert(0, str(path))
    try:
        import nn_engine
    except ImportError as exc:
        raise SystemExit(
            "Could not import nn_engine. Build it first:\n"
            "  cmake -S . -B build && cmake --build build --config Release"
        ) from exc
    return nn_engine


def load_track(engine, name=None):
    """Loads a track by library name, or the active one when name is None.

    Returns (Track, TrackFiles) - the caller needs the PNG path too, since the
    visualisers draw the circuit as a backdrop.
    """
    import tracks

    files = tracks.resolve(name)
    return engine.Track(str(files.mask), str(files.data)), files


def make_car_config(engine):
    cfg = engine.CarConfig()
    cfg.sensor_count = 5
    cfg.sensor_fov = 180.0
    cfg.sensor_range = 200.0
    return cfg


def make_sim_config(engine):
    cfg = engine.SimConfig()
    cfg.max_ticks = 2000
    cfg.stall_ticks = 240
    cfg.progress_weight = 100.0
    cfg.time_penalty = 0.01
    return cfg


def make_train_config(engine):
    cfg = engine.TrainConfig()
    cfg.population = 200
    cfg.hidden_layers = [12, 8]
    cfg.elite_count = 8
    cfg.tournament_size = 5
    cfg.mutation_rate = 0.15
    cfg.mutation_strength = 0.25
    cfg.seed = 1337
    return cfg
