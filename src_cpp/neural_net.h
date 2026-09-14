#ifndef NEURAL_NET_H
#define NEURAL_NET_H

#include "matrix.h"
#include <cstdint>
#include <random>
#include <string>
#include <vector>

// clanker's brain: a fixed-topology MLP bred by the genetic trainer.
// Copyable by design so a population can live in a std::vector.
class NeuralNet {
public:
  explicit NeuralNet(const std::vector<int> &topology);
  NeuralNet(const std::vector<int> &topology, std::mt19937 &rng);

  const std::vector<int> &get_topology() const { return topology; }
  int input_size() const { return topology.front(); }
  int output_size() const { return topology.back(); }

  // Hidden layers and the output layer both use tanh, so every output is
  // already in the -1..1 range the car controls expect.
  std::vector<float> forward(const std::vector<float> &input) const;
  Matrix forward(const Matrix &input) const;

  void randomize(std::mt19937 &rng);
  void randomize(uint32_t seed);
  void mutate(std::mt19937 &rng, float rate, float strength);

  // Uniform crossover: each gene is taken from one parent at random.
  static NeuralNet crossover(const NeuralNet &a, const NeuralNet &b,
                             std::mt19937 &rng);

  // Flat genome view, weights then biases, layer by layer.
  std::vector<float> flatten() const;
  void unflatten(const std::vector<float> &genes);
  int gene_count() const;

  void save(const std::string &path) const;
  static NeuralNet load(const std::string &path);

private:
  std::vector<int> topology;
  std::vector<Matrix> weights; // layer i: topology[i] x topology[i+1]
  std::vector<Matrix> biases;  // layer i: 1 x topology[i+1]

  void build();
};

#endif // NEURAL_NET_H
