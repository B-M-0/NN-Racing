#ifndef SIMULATION_H
#define SIMULATION_H

#include "car.h"
#include "neural_net.h"
#include "track.h"
#include <vector>

struct SimConfig {
  int max_ticks = 2000;   // hard episode cap
  int stall_ticks = 240;  // give up if no gate is cleared for this long
  float progress_weight = 100.0f;
  float time_penalty = 0.01f;
};

// One generation's worth of cars driving the same track.
class Simulation {
public:
  Simulation(const Track &track, const CarConfig &car_cfg, const SimConfig &cfg);

  // Takes a copy of the population and puts every car back on the line.
  // Copying keeps the drivers alive independently of the caller's vector.
  void reset(const std::vector<NeuralNet> &population);

  // Advances every living car by one tick. Returns false once all are done.
  bool step();

  // Runs every car to completion, splitting the field across worker threads.
  void run_parallel();

  const std::vector<Car> &get_cars() const { return cars; }
  int car_count() const { return (int)cars.size(); }
  int get_tick() const { return tick; }
  int alive_count() const;
  bool done() const { return alive_count() == 0; }

  // Index of the highest-fitness car, or -1 when the field is empty.
  int best_index() const;

  const Track &get_track() const { return track; }
  const CarConfig &get_car_config() const { return car_cfg; }

private:
  const Track &track;
  CarConfig car_cfg;
  SimConfig cfg;
  std::vector<NeuralNet> nets;
  std::vector<Car> cars;
  int tick = 0;

  void advance(Car &car, const NeuralNet &net, std::vector<float> &scratch);
  void score(Car &car);
};

#endif // SIMULATION_H
