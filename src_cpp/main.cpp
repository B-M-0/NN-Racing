// Headless training driver. Run from the repo root:
//   ./train --generations 200 --population 300 --out python_env/best.nn

#include "trainer.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

struct Options {
  std::string mask = "python_env/track_mask.bin";
  std::string data = "python_env/track_data.txt";
  std::string out = "python_env/best.nn";
  std::string resume;
  int generations = 100;
  TrainConfig train;
  SimConfig sim;
  CarConfig car;
};

void print_usage() {
  std::cout
      << "Usage: train [options]\n"
         "  --mask PATH          track occupancy grid (default python_env/track_mask.bin)\n"
         "  --data PATH          spawn + checkpoints (default python_env/track_data.txt)\n"
         "  --out PATH           where to write the best genome (default python_env/best.nn)\n"
         "  --resume PATH        seed the population from a saved genome\n"
         "  --generations N      generations to run (default 100)\n"
         "  --population N       cars per generation (default 200)\n"
         "  --elites N           genomes carried over untouched (default 8)\n"
         "  --mutation-rate F    fraction of genes mutated (default 0.15)\n"
         "  --mutation-strength F  mutation std dev (default 0.25)\n"
         "  --max-ticks N        episode length cap (default 2000)\n"
         "  --stall-ticks N      ticks without a gate before a car is retired (default 240)\n"
         "  --seed N             RNG seed (default 1337)\n";
}

bool parse(int argc, char **argv, Options &o) {
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    if (flag == "-h" || flag == "--help") {
      print_usage();
      return false;
    }
    if (i + 1 >= argc) {
      std::cerr << "Missing value for " << flag << "\n";
      return false;
    }
    std::string value = argv[++i];

    if (flag == "--mask") o.mask = value;
    else if (flag == "--data") o.data = value;
    else if (flag == "--out") o.out = value;
    else if (flag == "--resume") o.resume = value;
    else if (flag == "--generations") o.generations = std::stoi(value);
    else if (flag == "--population") o.train.population = std::stoi(value);
    else if (flag == "--elites") o.train.elite_count = std::stoi(value);
    else if (flag == "--mutation-rate") o.train.mutation_rate = std::stof(value);
    else if (flag == "--mutation-strength") o.train.mutation_strength = std::stof(value);
    else if (flag == "--max-ticks") o.sim.max_ticks = std::stoi(value);
    else if (flag == "--stall-ticks") o.sim.stall_ticks = std::stoi(value);
    else if (flag == "--seed") o.train.seed = (uint32_t)std::stoul(value);
    else {
      std::cerr << "Unknown option " << flag << "\n";
      print_usage();
      return false;
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  Options o;
  if (!parse(argc, argv, o))
    return argc > 1 ? 1 : 0;

  try {
    Track track(o.mask, o.data);
    std::cout << "Track " << track.get_width() << "x" << track.get_height()
              << ", " << track.checkpoint_count() << " gates, spawn ("
              << track.get_spawn().x << ", " << track.get_spawn().y << ")\n";

    Trainer trainer(track, o.car, o.sim, o.train);
    if (!o.resume.empty()) {
      trainer.seed_from(NeuralNet::load(o.resume));
      std::cout << "Seeded population from " << o.resume << "\n";
    }

    std::cout << "gen      best      mean   gates  laps  ticks\n";
    auto start = std::chrono::steady_clock::now();

    for (int g = 0; g < o.generations; ++g) {
      trainer.run_generation();
      const GenerationStats &s = trainer.last_stats();
      std::cout << std::setw(3) << s.generation << std::fixed
                << std::setprecision(1) << std::setw(10) << s.best_fitness
                << std::setw(10) << s.mean_fitness << std::setw(8)
                << s.best_checkpoints << std::setw(6) << s.best_laps
                << std::setw(7) << s.best_ticks << "\n";
      trainer.save_best(o.out);
    }

    auto secs = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start)
                    .count();
    std::cout << "Done in " << std::fixed << std::setprecision(1) << secs
              << "s. Best genome written to " << o.out << "\n";
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
