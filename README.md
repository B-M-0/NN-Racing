###WIP###
# NN-Racing

Cars learn to drive a track by neuroevolution. **All physics, sensing and
evolution run in C++**; pygame is used only to draw pixels and to edit the
track. Nothing in Python can change how a car behaves.

## Layout

| Path | Role |
| --- | --- |
| `src_cpp/matrix.*` | AVX2 matrix type |
| `src_cpp/neural_net.*` | Fixed-topology MLP: forward, mutate, crossover, save/load |
| `src_cpp/track.*` | Occupancy grid, raycasting, checkpoint gates |
| `src_cpp/car.*` | Car physics, collision, sensors, progress |
| `src_cpp/simulation.*` | One generation of cars; lockstep or parallel |
| `src_cpp/trainer.*` | Genetic algorithm: elitism, tournament, crossover, mutation |
| `src_cpp/main.cpp` | `train.exe`, the headless driver |
| `src_cpp/binding.cpp` | pybind11 module `nn_engine` |
| `python_env/tracks.py` | Track library + the active-track pointer |
| `python_env/generate_track.py` | Procedural circuits from a seed |
| `python_env/browser.py` | Browse, save and choose tracks |
| `python_env/editor.py` | Place spawn and checkpoint gates |
| `python_env/train.py` | Headless training (no window) |
| `python_env/watch.py` | Train with live rendering |
| `python_env/replay.py` | Replay a saved genome |

## Setup

```powershell
. ./init.ps1          # defines Build, Train, Watch, Replay, Editor, ExportTrack
ExportTrack           # bakes track.png -> track_mask.bin (once, and after any track edit)
Build                 # cmake + MSVC release build
```

Without `init.ps1`:

```powershell
.venv\Scripts\python.exe python_env\export_track.py
cmake -S . -B build -DPython_EXECUTABLE="$PWD\.venv\Scripts\python.exe"
cmake --build build --config Release
```

## Training

```powershell
Train --generations 200 --population 300      # headless, fastest
Watch --population 200                        # same trainer, rendered live
Replay                                        # watch python_env/best.nn drive
```

`train.exe --help` lists every knob (mutation rate, elites, episode caps, seed).
The best genome is written to `python_env/best.nn` after every generation, so
killing a run never loses progress. Resume with `--resume python_env/best.nn`.

`watch.py` keys: `SPACE` pause, `TAB` cycle render mode, `UP`/`DOWN` sim speed,
`R` fast-forward the generation, `S` save, `ESC` quit.

## How a car works

Each tick a car reads 5 rays (âˆ’90Â°â€¦+90Â°, 200px range, normalised) plus its own
normalised speed. That 6-vector goes through a `6 â†’ 12 â†’ 8 â†’ 2` tanh network.
The two outputs are acceleration and steering, each in âˆ’1â€¦1, applied with the
same constants the original pygame prototype used: `speed += accel * 0.15`,
`speed *= 0.96`, clamped to âˆ’2â€¦5, `angle += steer * 5`.

A car dies when it clears no gate for 240 ticks or hits the 2000-tick cap.
Fitness is `gates_cleared * 100` plus partial credit toward the next gate, minus
a small time penalty, so faster laps outrank slower ones.

## Tracks

A track is three files travelling together: the PNG, the spawn/gate data, and
the baked occupancy grid. `original` is the hand-drawn circuit at the repo
root; generated ones live in `python_env/tracks/`. Nothing ever overwrites
anything - choosing what to train on just writes a name into
`tracks/active.txt`.

### Browsing and choosing

```powershell
Browser
```

`TAB` switches between **BROWSE** (candidate circuits from consecutive seeds,
nothing written to disk until you press `S`) and **LIBRARY** (what you have
saved). `ENTER` on any track makes it the one training uses. `[` and `]` loosen
or tighten the corner limit, `N`/`P` page through seeds, `R` jumps to a random
page, `DEL` removes a saved track.

### Choosing from the command line

```powershell
Train --track seed42          # this run only
Watch --track seed42
Replay --track seed42
```

Omit `--track` and everything uses the active track.

### Generating without the browser

```powershell
python python_env\generate_track.py --seed 42
python python_env\generate_track.py --seed 42 --activate
```

A seed always produces the same circuit. Layouts are star-shaped control points
splined into a closed loop, then rejected unless the centreline stays at least
1.45 track widths from itself (no accidental shortcuts) and no corner exceeds
`--max-turn` degrees per 6px step. Raise `--max-turn` (default 14) for twistier
circuits; `--track-width` and `--gate-spacing` control the rest.

Genomes are track-specific. Training on a new circuit means starting fresh;
`--resume` across circuits is a deliberate transfer-learning experiment, not a
shortcut.

## Changing the track

Run `Editor`, right-click to move the spawn, left-click twice per gate. Gates
must be in driving order â€” they are the progress metric, not decoration. Press
`E` in the editor (or run `ExportTrack`) after editing `track.png` itself.

Changing `sensor_count` or `hidden_layers` in `python_env/common.py` changes the
network topology, which invalidates existing `.nn` files. Delete `best.nn` when
you do.
