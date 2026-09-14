#include "simulation.h"

#include <algorithm>
#include <stdexcept>
#include <thread>

Simulation::Simulation(const Track &track, const CarConfig &car_cfg,
                       const SimConfig &cfg)
    : track(track), car_cfg(car_cfg), cfg(cfg) {}

void Simulation::reset(const std::vector<NeuralNet> &population) {
  if (population.empty())
    throw std::invalid_argument("Simulation::reset: empty population");
  for (const NeuralNet &net : population) {
    if (net.input_size() != car_cfg.input_size())
      throw std::invalid_argument(
          "Simulation::reset: network input size does not match sensor count");
    if (net.output_size() != 2)
      throw std::invalid_argument(
          "Simulation::reset: network must have 2 outputs (accel, steer)");
  }

  nets = population;
  cars.assign(population.size(), Car());
  for (Car &car : cars)
    car.reset(track, car_cfg);
  tick = 0;
}

void Simulation::score(Car &car) {
  car.fitness = car.progress(track, car_cfg) * cfg.progress_weight -
                (float)car.ticks * cfg.time_penalty;
}

void Simulation::advance(Car &car, const NeuralNet &net,
                         std::vector<float> &scratch) {
  car.observe(car_cfg, scratch);
  std::vector<float> out = net.forward(scratch);
  car.step(track, car_cfg, out[0], out[1]);
  score(car);

  if (car.ticks >= cfg.max_ticks || car.stall_ticks >= cfg.stall_ticks)
    car.alive = false;
}

bool Simulation::step() {
  if (nets.empty())
    throw std::logic_error("Simulation::step: reset() was never called");

  std::vector<float> scratch;
  bool any = false;
  for (size_t i = 0; i < cars.size(); ++i) {
    if (!cars[i].alive)
      continue;
    advance(cars[i], nets[i], scratch);
    any = any || cars[i].alive;
  }
  tick++;
  return any;
}

void Simulation::run_parallel() {
  if (nets.empty())
    throw std::logic_error("Simulation::run_parallel: reset() was never called");

  unsigned int workers = std::thread::hardware_concurrency();
  if (workers == 0)
    workers = 2;
  workers = std::min<unsigned int>(workers, (unsigned int)cars.size());

  // Cars never interact and the track is read-only, so each worker can drive
  // its slice of the field through a whole episode without synchronising.
  auto drive_range = [&](size_t begin, size_t end) {
    std::vector<float> scratch;
    for (size_t i = begin; i < end; ++i) {
      Car &car = cars[i];
      while (car.alive)
        advance(car, nets[i], scratch);
    }
  };

  if (workers <= 1) {
    drive_range(0, cars.size());
  } else {
    std::vector<std::thread> threads;
    size_t per = cars.size() / workers;
    size_t begin = 0;
    for (unsigned int w = 0; w < workers; ++w) {
      size_t end = (w == workers - 1) ? cars.size() : begin + per;
      threads.emplace_back(drive_range, begin, end);
      begin = end;
    }
    for (std::thread &t : threads)
      t.join();
  }

  tick = 0;
  for (const Car &car : cars)
    tick = std::max(tick, car.ticks);
}

int Simulation::alive_count() const {
  int n = 0;
  for (const Car &car : cars)
    n += car.alive ? 1 : 0;
  return n;
}

int Simulation::best_index() const {
  if (cars.empty())
    return -1;
  int best = 0;
  for (size_t i = 1; i < cars.size(); ++i)
    if (cars[i].fitness > cars[best].fitness)
      best = (int)i;
  return best;
}
