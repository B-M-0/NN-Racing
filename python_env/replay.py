"""Replay a saved genome at real time.

    python python_env/replay.py [path/to/best.nn]

  SPACE  pause     R  restart     ESC  quit
"""

import argparse
import sys

import pygame

import common
import render


def parse_args():
    p = argparse.ArgumentParser(description="Replay a trained genome.")
    p.add_argument("genome", nargs="?", default=str(common.BEST_GENOME))
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--track", default=None,
                   help="library track name; defaults to the active track")
    return p.parse_args()


def main():
    args = parse_args()
    engine = common.load_engine()
    track, files = common.load_track(engine, args.track)

    car_cfg = common.make_car_config(engine)
    sim_cfg = common.make_sim_config(engine)
    # A trained car should be allowed to keep lapping rather than time out.
    sim_cfg.max_ticks = args.max_ticks
    sim_cfg.stall_ticks = args.max_ticks

    try:
        net = engine.NeuralNet.load(args.genome)
    except RuntimeError as exc:
        raise SystemExit(f"{exc}\nTrain one first: python python_env/train.py")

    sim = engine.Simulation(track, car_cfg, sim_cfg)
    sim.reset([net])

    pygame.init()
    screen = pygame.display.set_mode((track.width, track.height))
    pygame.display.set_caption(f"NN-Racing - replay {args.genome} on {files.name}")
    clock = pygame.time.Clock()
    font = render.fonts()
    backdrop = pygame.image.load(str(files.png)).convert()

    paused = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    sim.reset([net])

        if not paused:
            sim.step()

        car = sim.get_car(0)
        screen.blit(backdrop, (0, 0))
        render.draw_checkpoints(screen, track, car.cp_index, font["label"])
        render.draw_car(screen, car, car_cfg, render.CAR_BEST, sensors=True)

        render.draw_lines(screen, font["hud"], [
            f"tick {sim.tick}",
            f"laps {car.laps}   gates {car.cp_passed}",
            f"speed {car.speed:5.2f}   fitness {car.fitness:8.1f}",
            "FINISHED" if not car.alive else ("PAUSED" if paused else "RUNNING"),
        ])
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
