"""Procedurally generate a closed racing circuit from a seed.

    python python_env/generate_track.py --seed 42
    python python_env/generate_track.py --seed 42 --install

Writes three files per track: the PNG, the checkpoint/spawn data, and the
baked occupancy grid. By default they land in python_env/tracks/ under the
seed name; --install also copies them over the active track.png /
track_data.txt / track_mask.bin so the trainer picks them up.

The same seed always produces the same circuit.
"""

import argparse
import math
import random
import sys

import pygame

import tracks as track_lib

WALL_COLOUR = (0, 0, 0)         # must threshold as wall (all channels < 20)
SURFACE_COLOUR = (90, 90, 95)   # drivable
EDGE_COLOUR = (150, 150, 155)   # kerb, cosmetic only


# ---------------------------------------------------------------- geometry

def catmull_rom(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    def axis(a0, a1, a2, a3):
        return 0.5 * ((2 * a1)
                      + (-a0 + a2) * t
                      + (2 * a0 - 5 * a1 + 4 * a2 - a3) * t2
                      + (-a0 + 3 * a1 - 3 * a2 + a3) * t3)
    return (axis(p0[0], p1[0], p2[0], p3[0]), axis(p0[1], p1[1], p2[1], p3[1]))


def spline_loop(control, samples_per_segment=24):
    """Closed Catmull-Rom spline through every control point."""
    n = len(control)
    out = []
    for i in range(n):
        p0, p1 = control[(i - 1) % n], control[i]
        p2, p3 = control[(i + 1) % n], control[(i + 2) % n]
        for s in range(samples_per_segment):
            out.append(catmull_rom(p0, p1, p2, p3, s / samples_per_segment))
    return out


def resample(points, spacing):
    """Re-space a closed polyline to roughly uniform arc length."""
    out = [points[0]]
    carry = 0.0
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg == 0:
            continue
        d = spacing - carry
        while d < seg:
            t = d / seg
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            d += spacing
        carry = seg - (d - spacing)
    # The loop closes back on itself; drop a final point that lands on the first.
    if len(out) > 1 and math.dist(out[-1], out[0]) < spacing * 0.5:
        out.pop()
    return out


def min_self_clearance(points, ignore_span):
    """Closest approach between two points that are far apart along the loop.

    This is what catches a circuit folding back onto itself: if two distant
    parts of the centreline pass within a track width, the ribbon merges into
    a shortcut and the checkpoint order becomes meaningless.
    """
    n = len(points)
    worst = float("inf")
    for i in range(n):
        for j in range(i + ignore_span, n):
            if min(j - i, n - (j - i)) < ignore_span:
                continue
            d = math.dist(points[i], points[j])
            if d < worst:
                worst = d
    return worst


def max_turn_degrees(points):
    """Sharpest direction change between consecutive segments."""
    n = len(points)
    worst = 0.0
    for i in range(n):
        a, b, c = points[i], points[(i + 1) % n], points[(i + 2) % n]
        v1 = math.atan2(b[1] - a[1], b[0] - a[0])
        v2 = math.atan2(c[1] - b[1], c[0] - b[0])
        turn = abs(math.degrees(v2 - v1))
        turn = min(turn, 360 - turn)
        worst = max(worst, turn)
    return worst


def build_centreline(rng, width, height, track_width, max_turn=14.0, attempts=300):
    """Star-shaped control points, splined, then rejected if undrivable.

    Sampling radii around a centre guarantees the raw control polygon cannot
    self-intersect; splining can still pinch it, hence the clearance check.
    """
    margin = track_width * 0.5 + 14
    cx, cy = width / 2.0, height / 2.0
    rx, ry = cx - margin, cy - margin
    spacing = 6.0
    ignore_span = int((track_width * 2.5) / spacing)

    for attempt in range(attempts):
        lobes = rng.randint(7, 13)
        jitter = rng.uniform(0.35, 0.62)
        control = []
        for i in range(lobes):
            ang = (2 * math.pi * i / lobes) + rng.uniform(-0.18, 0.18) * (2 * math.pi / lobes)
            scale = 1.0 - rng.uniform(0.0, jitter)
            control.append((cx + math.cos(ang) * rx * scale,
                            cy + math.sin(ang) * ry * scale))

        line = resample(spline_loop(control), spacing)
        if len(line) < 40:
            continue
        if min_self_clearance(line, ignore_span) < track_width * 1.45:
            continue
        if max_turn_degrees(line) > max_turn:
            continue
        return line, attempt + 1

    raise SystemExit(
        f"Could not find a drivable layout for this seed in {attempts} attempts. "
        "Try another --seed, a higher --max-turn, a narrower --track-width, "
        "or a larger canvas."
    )


# ---------------------------------------------------------------- rendering

def draw_track(surface, centreline, track_width):
    surface.fill(WALL_COLOUR)
    half = track_width / 2.0
    # Overlapping discs along the centreline give a smooth ribbon with hard,
    # alias-free edges, which is what the wall threshold needs.
    for x, y in centreline:
        pygame.draw.circle(surface, EDGE_COLOUR, (int(x), int(y)), int(half))
    for x, y in centreline:
        pygame.draw.circle(surface, SURFACE_COLOUR, (int(x), int(y)), int(half) - 3)


def make_gates(centreline, track_width, spacing_px, sample_spacing=6.0):
    """Gates perpendicular to the centreline, in driving order.

    Index 0 sits one spacing ahead of the spawn so the car starts facing it.
    """
    step = max(2, int(round(spacing_px / sample_spacing)))
    half = track_width * 0.5 * 0.92
    n = len(centreline)
    gates = []
    for i in range(step, n, step):
        ax, ay = centreline[(i - 1) % n]
        bx, by = centreline[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        mag = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / mag, dx / mag
        px, py = centreline[i]
        gates.append(((px + nx * half, py + ny * half),
                      (px - nx * half, py - ny * half)))
    return gates


# ---------------------------------------------------------------- api

Circuit = __import__("collections").namedtuple(
    "Circuit", "seed surface spawn gates centreline length attempts")


def generate(seed, width=1152, height=648, track_width=76.0,
             gate_spacing=90.0, max_turn=14.0):
    """Builds one circuit. Deterministic in `seed`. Requires pygame to be init'd."""
    rng = random.Random(seed)
    centreline, attempts = build_centreline(rng, width, height, track_width, max_turn)
    gates = make_gates(centreline, track_width, gate_spacing)

    surface = pygame.Surface((width, height))
    draw_track(surface, centreline, track_width)

    length = sum(math.dist(centreline[i], centreline[(i + 1) % len(centreline)])
                 for i in range(len(centreline)))
    return Circuit(seed, surface, centreline[0], gates, centreline, length, attempts)


def name_for(seed):
    return f"seed{seed}"


# ---------------------------------------------------------------- driver

def parse_args():
    p = argparse.ArgumentParser(description="Generate a random circuit from a seed.")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--width", type=int, default=1152)
    p.add_argument("--height", type=int, default=648)
    p.add_argument("--track-width", type=float, default=76.0,
                   help="drivable width in pixels (car is 20x10)")
    p.add_argument("--gate-spacing", type=float, default=90.0,
                   help="distance between checkpoint gates in pixels")
    p.add_argument("--max-turn", type=float, default=14.0,
                   help="sharpest allowed corner in degrees per 6px step; "
                        "raise for twistier circuits, lower for flowing ones")
    p.add_argument("--activate", action="store_true",
                   help="make this the track that training uses")
    return p.parse_args()


def main():
    args = parse_args()
    pygame.init()

    circuit = generate(args.seed, args.width, args.height, args.track_width,
                       args.gate_spacing, args.max_turn)
    name = name_for(args.seed)
    files = track_lib.save(name, circuit.surface, circuit.spawn, circuit.gates)
    pygame.quit()

    print(f"{name}: {circuit.length:.0f}px lap, {len(circuit.gates)} gates, "
          f"found on attempt {circuit.attempts}")
    print(f"  {files.png}\n  {files.data}\n  {files.mask}")

    if args.activate:
        track_lib.set_active(name)
        print(f"Training will now use '{name}'. A best.nn trained on another "
              "circuit will not transfer - start fresh.")
    else:
        print(f"Saved to the library. Train on it with:  --track {name}")
        print("Browse and activate tracks with:  python python_env\\browser.py")


if __name__ == "__main__":
    main()
    sys.exit(0)
