#include "trainer.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
std::vector<int> make_topology(const CarConfig &car_cfg,
                               const std::vector<int> &hidden) {
  std::vector<int> topo;
  topo.push_back(car_cfg.input_size());
  topo.insert(topo.end(), hidden.begin(), hidden.end());
  topo.push_back(2); // accel, steer
  return topo;
}
} // namespace

Trainer::Trainer(const Track &track, const CarConfig &car_cfg,
                 const SimConfig &sim_cfg, const TrainConfig &train_cfg)
    : track(track), car_cfg(car_cfg), sim_cfg(sim_cfg), train_cfg(train_cfg),
      sim(track, car_cfg, sim_cfg),
      best_ever(make_topology(car_cfg, train_cfg.hidden_layers)),
      best_ever_fitness(-std::numeric_limits<float>::infinity()),
      rng(train_cfg.seed) {
  if (train_cfg.population < 2)
    throw std::invalid_argument("Trainer: population must be at least 2");
  if (train_cfg.elite_count < 0 ||
      train_cfg.elite_count >= train_cfg.population)
    throw std::invalid_argument("Trainer: elite_count must be < population");
  if (train_cfg.tournament_size < 1)
    throw std::invalid_argument("Trainer: tournament_size must be >= 1");

  std::vector<int> topo = topology();
  population.reserve(train_cfg.population);
  for (int i = 0; i < train_cfg.population; ++i)
    population.push_back(NeuralNet(topo, rng));
  best_ever = population[0];
}

std::vector<int> Trainer::topology() const {
  return make_topology(car_cfg, train_cfg.hidden_layers);
}

void Trainer::begin_generation() { sim.reset(population); }

bool Trainer::step() { return sim.step(); }

int Trainer::tournament(const std::vector<float> &fitness) {
  std::uniform_int_distribution<int> pick(0, (int)fitness.size() - 1);
  int best = pick(rng);
  for (int i = 1; i < train_cfg.tournament_size; ++i) {
    int c = pick(rng);
    if (fitness[c] > fitness[best])
      best = c;
  }
  return best;
}

void Trainer::end_generation() {
  const std::vector<Car> &cars = sim.get_cars();
  if (cars.size() != population.size())
    throw std::logic_error("Trainer::end_generation: begin_generation() was "
                           "never called for this generation");

  std::vector<float> fitness(cars.size());
  for (size_t i = 0; i < cars.size(); ++i)
    fitness[i] = cars[i].fitness;

  std::vector<int> order(cars.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return fitness[a] > fitness[b]; });

  int champion = order[0];
  stats.generation = generation;
  stats.best_fitness = fitness[champion];
  stats.mean_fitness =
      std::accumulate(fitness.begin(), fitness.end(), 0.0f) / (float)fitness.size();
  stats.best_checkpoints = cars[champion].cp_passed;
  stats.best_laps = cars[champion].laps;
  stats.best_ticks = cars[champion].ticks;

  if (fitness[champion] > best_ever_fitness) {
    best_ever_fitness = fitness[champion];
    best_ever = population[champion];
  }

  std::vector<NeuralNet> next;
  next.reserve(population.size());
  for (int i = 0; i < train_cfg.elite_count; ++i)
    next.push_back(population[order[i]]);

  while (next.size() < population.size()) {
    int a = tournament(fitness);
    int b = tournament(fitness);
    NeuralNet child = NeuralNet::crossover(population[a], population[b], rng);
    child.mutate(rng, train_cfg.mutation_rate, train_cfg.mutation_strength);
    next.push_back(std::move(child));
  }

  population = std::move(next);
  generation++;
}

void Trainer::run_generation() {
  begin_generation();
  sim.run_parallel();
  end_generation();
}

void Trainer::seed_from(const NeuralNet &net) {
  if (net.get_topology() != topology())
    throw std::invalid_argument(
        "Trainer::seed_from: genome topology does not match the trainer's");

  population.clear();
  population.push_back(net);
  while ((int)population.size() < train_cfg.population) {
    NeuralNet child = net;
    child.mutate(rng, train_cfg.mutation_rate, train_cfg.mutation_strength);
    population.push_back(std::move(child));
  }
  best_ever = net;
  best_ever_fitness = -std::numeric_limits<float>::infinity();
}
