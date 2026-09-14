#ifndef TRAINER_H
#define TRAINER_H

#include "simulation.h"
#include <cstdint>
#include <random>
#include <string>
#include <vector>

struct TrainConfig {
  int population = 200;
  std::vector<int> hidden_layers = {12, 8};
  int elite_count = 8;      // copied into the next generation untouched
  int tournament_size = 5;  // larger means stronger selection pressure
  float mutation_rate = 0.15f;
  float mutation_strength = 0.25f;
  uint32_t seed = 1337;
};

struct GenerationStats {
  int generation = 0;
  float best_fitness = 0.0f;
  float mean_fitness = 0.0f;
  int best_checkpoints = 0;
  int best_laps = 0;
  int best_ticks = 0;
};

class Trainer {
public:
  Trainer(const Track &track, const CarConfig &car_cfg, const SimConfig &sim_cfg,
          const TrainConfig &train_cfg);

  // Stepped interface, for watching a generation play out.
  void begin_generation();
  bool step();

  // Scores the finished generation and breeds the next one.
  void end_generation();

  // Headless equivalent of begin + step-to-completion + end.
  void run_generation();

  int get_generation() const { return generation; }
  const GenerationStats &last_stats() const { return stats; }
  float best_fitness_ever() const { return best_ever_fitness; }

  Simulation &get_simulation() { return sim; }
  const Simulation &get_simulation() const { return sim; }
  const NeuralNet &best_net() const { return best_ever; }

  void save_best(const std::string &path) const { best_ever.save(path); }

  // Reseeds the population from a saved genome: one exact copy, the rest
  // mutated variants.
  void seed_from(const NeuralNet &net);

private:
  const Track &track;
  CarConfig car_cfg;
  SimConfig sim_cfg;
  TrainConfig train_cfg;

  Simulation sim;
  std::vector<NeuralNet> population;
  NeuralNet best_ever;
  float best_ever_fitness;
  GenerationStats stats;
  int generation = 0;
  std::mt19937 rng;

  std::vector<int> topology() const;
  int tournament(const std::vector<float> &fitness);
};

#endif // TRAINER_H
