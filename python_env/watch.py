"""Watch training happen. The C++ trainer still owns every bit of physics -
this loop only calls step() and draws whatever the simulation reports.

    python python_env/watch.py

  SPACE  pause            TAB  cycle render mode (all / best / off)
  UP/DN  sim speed        S    save the best genome so far
  R      skip to the end of this generation      ESC  quit
"""

import argparse
import sys

import pygame

import common
import render

MODES = ["all", "best", "off"]


def parse_args():
    p = argparse.ArgumentParser(description="Train with live visualisation.")
    p.add_argument("--generations", type=int, default=0, help="0 runs until you quit")
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--out", default=str(common.BEST_GENOME))
    p.add_argument("--resume", default=None)
    p.add_argument("--track", default=None,
                   help="library track name; defaults to the active track")
    return p.parse_args()


def main():
    args = parse_args()
    engine = common.load_engine()
    track, files = common.load_track(engine, args.track)

    car_cfg = common.make_car_config(engine)
    sim_cfg = common.make_sim_config(engine)
    train_cfg = common.make_train_config(engine)
    if args.population is not None:
        train_cfg.population = args.population

    trainer = engine.Trainer(track, car_cfg, sim_cfg, train_cfg)
    if args.resume:
        trainer.seed_from(engine.NeuralNet.load(args.resume))

    pygame.init()
    screen = pygame.display.set_mode((track.width, track.height))
    pygame.display.set_caption(f"NN-Racing - training on {files.name}")
    clock = pygame.time.Clock()
    font = render.fonts()
    backdrop = pygame.image.load(str(files.png)).convert()

    mode = 0
    paused = False
    steps_per_frame = 1
    trainer.begin_generation()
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
                elif event.key == pygame.K_TAB:
                    mode = (mode + 1) % len(MODES)
                elif event.key == pygame.K_UP:
                    steps_per_frame = min(steps_per_frame * 2, 512)
                elif event.key == pygame.K_DOWN:
                    steps_per_frame = max(steps_per_frame // 2, 1)
                elif event.key == pygame.K_s:
                    trainer.save_best(args.out)
                    print(f"Saved best genome to {args.out}")
                elif event.key == pygame.K_r:
                    while trainer.step():
                        pass

        sim = trainer.simulation

        if not paused:
            for _ in range(steps_per_frame):
                if not trainer.step():
                    trainer.end_generation()
                    s = trainer.stats
                    print(f"gen {s.generation:3d}  best {s.best_fitness:9.1f}  "
                          f"mean {s.mean_fitness:9.1f}  gates {s.best_checkpoints:4d}  "
                          f"laps {s.best_laps:3d}")
                    trainer.save_best(args.out)
                    if args.generations and trainer.generation >= args.generations:
                        running = False
                    trainer.begin_generation()
                    sim = trainer.simulation
                    break

        screen.blit(backdrop, (0, 0))
        best = sim.best_index
        leader = sim.get_car(best) if best >= 0 else None
        render.draw_checkpoints(screen, track,
                                leader.cp_index if leader else None, font["label"])

        if MODES[mode] == "all":
            for i in range(sim.car_count):
                car = sim.get_car(i)
                if i == best:
                    continue
                colour = render.CAR_BODY if car.alive else render.CAR_DEAD
                render.draw_car(screen, car, car_cfg, colour)
        if leader is not None and MODES[mode] != "off":
            render.draw_car(screen, leader, car_cfg, render.CAR_BEST, sensors=True)

        hud = [
            f"{files.name}   gen {trainer.generation}   tick {sim.tick}",
            f"alive {sim.alive_count}/{sim.car_count}",
            f"leader fit {leader.fitness:8.1f}" if leader else "leader --",
            f"leader gates {leader.cp_passed}  laps {leader.laps}" if leader else "",
            f"best ever {trainer.best_fitness_ever:8.1f}",
            f"speed x{steps_per_frame}   render {MODES[mode]}" + ("   PAUSED" if paused else ""),
        ]
        render.draw_lines(screen, font["hud"], hud)
        pygame.display.flip()
        clock.tick(60)

    trainer.save_best(args.out)
    print(f"Saved best genome to {args.out}")
    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
