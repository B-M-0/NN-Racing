"""Track editor: place the spawn point and the checkpoint gates the trainer
scores against. Writes track_data.txt.

    python python_env/editor.py

  L-Click x2  new gate            R-Click  set spawn
  Z / BKSP    remove last gate    C        clear all gates
  E           re-export track_mask.bin from track.png
  ESC         quit
"""

import os
import sys

import pygame

import common
import export_track
import render

SPAWN_COLOUR = (0, 200, 255)


def save(spawn, gates):
    with open(common.TRACK_DATA, "w") as f:
        f.write(f"{int(spawn[0])},{int(spawn[1])}\n")
        for a, b in gates:
            f.write(f"{int(a[0])},{int(a[1])}|{int(b[0])},{int(b[1])}\n")


def load(default_spawn):
    if not common.TRACK_DATA.exists():
        return list(default_spawn), []
    spawn = list(default_spawn)
    gates = []
    with open(common.TRACK_DATA) as f:
        lines = [line.strip() for line in f if line.strip()]
    if lines:
        spawn = [int(float(v)) for v in lines[0].split(",")]
    for line in lines[1:]:
        if "|" not in line:
            continue
        a_s, b_s = line.split("|")
        a = [int(float(v)) for v in a_s.split(",")]
        b = [int(float(v)) for v in b_s.split(",")]
        gates.append((a, b))
    return spawn, gates


def main():
    pygame.init()
    track_image = pygame.image.load(str(common.TRACK_IMAGE))
    width, height = track_image.get_size()
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("NN-Racing - track editor")
    track_image = track_image.convert()
    clock = pygame.time.Clock()
    font = render.fonts()

    spawn, gates = load((width // 2, height // 2))
    pending = None
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if pending is None:
                        pending = event.pos
                    else:
                        gates.append((list(pending), list(event.pos)))
                        pending = None
                        save(spawn, gates)
                elif event.button == 3:
                    spawn = list(event.pos)
                    save(spawn, gates)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_z, pygame.K_BACKSPACE):
                    if gates:
                        gates.pop()
                        save(spawn, gates)
                elif event.key == pygame.K_c:
                    gates = []
                    pending = None
                    save(spawn, gates)
                elif event.key == pygame.K_e:
                    export_track.export()

        screen.blit(track_image, (0, 0))

        for i, (a, b) in enumerate(gates):
            pygame.draw.line(screen, render.GATE, a, b, 3)
            screen.blit(font["label"].render(str(i + 1), True, render.GATE), (a[0], a[1] - 20))

        if pending is not None:
            pygame.draw.line(screen, (200, 200, 200), pending, pygame.mouse.get_pos(), 1)

        pygame.draw.circle(screen, SPAWN_COLOUR, spawn, 7, 2)
        pygame.draw.circle(screen, SPAWN_COLOUR, spawn, 2)

        render.draw_lines(screen, font["small"], [
            "L-Click x2: new gate",
            "R-Click: set spawn",
            "Z / Backspace: remove last gate",
            "C: clear all gates",
            "E: re-export track_mask.bin",
            f"{len(gates)} gates    spawn {spawn[0]},{spawn[1]}",
        ], spacing=17)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
