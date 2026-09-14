"""Headless training. No window, no frame rate - the C++ trainer runs flat out.

    python python_env/train.py --generations 200

Use watch.py instead if you want to see the cars while they learn.
"""

import argparse
import time

import common


def parse_args():
    p = argparse.ArgumentParser(description="Train racing networks headlessly.")
    p.add_argument("--generations", type=int, default=100)
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default=str(common.BEST_GENOME))
    p.add_argument("--resume", default=None, help="seed the population from a saved genome")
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
    if args.seed is not None:
        train_cfg.seed = args.seed

    trainer = engine.Trainer(track, car_cfg, sim_cfg, train_cfg)
    if args.resume:
        trainer.seed_from(engine.NeuralNet.load(args.resume))
        print(f"Seeded population from {args.resume}")

    print(f"Track '{files.name}' {track.width}x{track.height}, "
          f"{len(track.checkpoints)} gates")
    print(f"Population {train_cfg.population}, topology "
          f"{[car_cfg.input_size] + list(train_cfg.hidden_layers) + [2]}")
    print("gen      best      mean   gates  laps  ticks")

    start = time.perf_counter()
    for _ in range(args.generations):
        trainer.run_generation()
        s = trainer.stats
        print(f"{s.generation:3d} {s.best_fitness:9.1f} {s.mean_fitness:9.1f} "
              f"{s.best_checkpoints:7d} {s.best_laps:5d} {s.best_ticks:6d}")
        trainer.save_best(args.out)

    elapsed = time.perf_counter() - start
    print(f"Done in {elapsed:.1f}s. Best genome written to {args.out}")


if __name__ == "__main__":
    main()
