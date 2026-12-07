###WIP###
# NN-Racing

Cars learn to drive a track by neuroevolution. **All physics, sensing and
evolution run in C++**; pygame is used only to draw pixels and to edit the
track. Nothing in Python can change how a car behaves.

## Layout

| Path | Role |
| --- | --- |
| `src_cpp/matrix.*` | Row- or column-major matrix. Multiply uses an AVX2 2×6 tiled kernel for row × column operands, a scalar loop otherwise (what training uses), and threads for large products |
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
Build                 # cmake + clang-cl release build
```

Without `init.ps1`, from a "Developer PowerShell for VS 2022" prompt:

```powershell
.venv\Scripts\python.exe python_env\export_track.py
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD\.venv\Scripts\python.exe"
cmake --build build
```

The build uses clang-cl and Ninja from Visual Studio 2022, which needs the
**C++ Clang Compiler for Windows** component (Visual Studio Installer → Modify →
Individual components). Outputs land in `build\` (e.g. `build\train.exe`).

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

## Performance

Training runs about **1.9× faster** than the GitHub `main` version
(`ab1d1d3`), with the same training results. Measured on a Ryzen 7 7435HS
(Zen 3+), built with clang-cl 19.

### What the profiler found

CPU sampling (Visual Studio profiler) of `train.exe --generations 30
--population 200`, before and after:

| Hot spot (self CPU) | Before | After |
| --- | --- | --- |
| `msvcp140.dll` (`std::thread::hardware_concurrency`) | **50.7%** | gone |
| `Track::raycast` | 9.7% | 22.2% |
| `ucrtbase.dll` (two C runtime functions) | 10.1% + 5.0% | 18.9% + 10.1% |
| `Matrix::operator*` inner loop | 4.3% | 9.3% |
| **Total samples, same workload** | **11,514** | **6,527** |

Half of all CPU time went to `std::thread::hardware_concurrency()`.
`Matrix::operator*` called it on every multiply: 3 times per network
evaluation, for every car on every tick. Each call asks Windows for the CPU
count and costs about 0.9 µs. It's now read once, at startup.

![Profile before: msvcp140.dll at 50.7%](docs/profiling/profile_before.png)
![Profile after: msvcp140.dll gone](docs/profiling/profile_after.png)

### LLVM-MCA: what the model showed, and what it couldn't

LLVM-MCA simulates how a loop's instructions flow through one CPU core
(`-mcpu=znver3`). It reports cycles per iteration, which execution ports are
busy, and which instructions wait on earlier results.

| Loop | Cycles / iteration | Limited by | Finding |
| --- | --- | --- | --- |
| Raycast step, float (original) | **5.1** | FP2/FP3 ports at 3.5 cycles/step, plus a 3-cycle float-add chain | 2.0 of those 3.5 cycles are the two float-to-int conversions, `(int)px, (int)py` |
| Raycast step, 16.16 fixed point | **3.8** | Moving values out of vector registers (FP45 at 3.5) | Clang packed `px`/`py` into one vector register (`vpaddd`). Extracting them again (`vmovd`, `vpextrd`) is the new floor, so the gain stopped short of the ~3 cycles a plain integer loop would reach |
| `Matrix::operator*` standard path, row × row (what training uses) | **4.1** per multiply-add | One running sum: each FMA waits ~4 cycles for the last | 7 values that never change (layout flags, sizes, data pointers) are reloaded every iteration, and the layout is branched on per element |

Fixed-point stepping changes rounding. So it was checked against the original
on 1,000,000 random rays: **99.89% return the same distance**, and most of the
rest differ by 1 px.

**Why a 26% faster loop barely moved training time.** The profile shows the
raycast was 9.7% of CPU, so making it 26% faster can save at most ~2.5%
overall: within run-to-run noise. LLVM-MCA also models only the instructions
in a loop, assuming every load hits L1 cache and no function is called. The
real 50% hotspot was a library call (`hardware_concurrency`), which no amount
of loop analysis could have found. Profiling first would have shown that; the
loop work became worth more once that hotspot was gone, because the raycast's
share rose to 22%.

**What the standard-path result points to.** Small layers with one long chain
of dependent adds are latency-bound. Computing all of a layer's outputs at
once instead gives independent chains, each in its own vector lane. That's the
next target, since `NeuralNet::forward` is still ~62% of CPU.

**Method notes.**
- The marker statements changed the generated code. With markers in the
  raycast loop, the compiler reloaded `width`, `height` and the grid pointer
  every step instead of keeping them in registers. So compare marker-based
  reports only with each other.
- A loop with branches inside (the standard path's layout checks) can't be
  marked. The compiler places the branch targets out of order, and LLVM-MCA
  reads the file top to bottom, so it found `END` before `BEGIN`. That loop was
  analysed by copying out the path that actually runs (both operands
  row-major), in execution order.

### Training comparison

`tools/compare_training.ps1` builds this version and `main` with identical
flags and trains both on the same track and seeds (7 seeds, 100 generations,
population 200):

| | `main` (`ab1d1d3`) | This version |
| --- | --- | --- |
| Time per run | 12.5 s (9.9–14.2) | **6.4 s** (5.9–7.5) |
| Final best fitness | 7,680 | 7,675 |
| Runs completing 2 laps | 7/7 | 7/7 |

Those times are for both changes together. To measure them separately, build a
third version that takes `track.cpp` (the raycast) from `main`:

```powershell
powershell -File tools\compare_training.ps1 -Seeds 1,2,3,4,5,6,7,8
powershell -File tools\compare_training.ps1 -FromBaseline track.cpp   # split the two changes
```

The raycast change shifts sensor readings slightly, so the same seed doesn't
reproduce the same run, and the script compares averages across seeds. Each
version on its own is deterministic.

### Running LLVM-MCA

`src_cpp/mca_markers.h` defines `MCA_BEGIN(name)` / `MCA_END(name)`. They
expand to nothing in a normal build. Compiling with `/DNN_MCA` turns them into
LLVM-MCA region comments in the assembly:

```powershell
$LLVM = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin"
& "$LLVM\clang-cl.exe" /O2 /Ob2 /DNDEBUG /EHsc -std:c++17 -MD /arch:AVX2 /DNN_MCA -Isrc_cpp `
    /c src_cpp\track.cpp /FA /Fatools\mca\reports\track.s /Fotools\mca\reports\track.obj
& "$LLVM\llvm-mca.exe" -mcpu=znver3 -bottleneck-analysis tools\mca\reports\track.s
```

Profiler sessions (`*.diagsession`) are not committed: they're large, need
Visual Studio to open, and the screenshots above hold the results.

## How a car works

Each tick a car reads 5 rays (180° FOV, 200px range, normalised) plus its own
normalised speed. That 6-vector goes through a `6 → 12 → 8 → 2` tanh network.
The two outputs are acceleration and steering, each in −1…1, applied with the
same constants the original pygame prototype used: `speed += accel * 0.15`,
`speed *= 0.96`, clamped to −2…5, `angle += steer * 5`.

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
must be in driving order — they are the progress metric, not decoration. Press
`E` in the editor (or run `ExportTrack`) after editing `track.png` itself.

Changing `sensor_count` or `hidden_layers` in `python_env/common.py` changes the
network topology, which invalidates existing `.nn` files. Delete `best.nn` when
you do.
