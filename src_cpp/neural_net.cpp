#include "neural_net.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {
constexpr char GENOME_MAGIC[4] = {'N', 'N', 'G', '1'};
float tanh_activation(float x) { return std::tanh(x); }
} // namespace

NeuralNet::NeuralNet(const std::vector<int> &topology) : topology(topology) {
  build();
}

NeuralNet::NeuralNet(const std::vector<int> &topology, std::mt19937 &rng)
    : topology(topology) {
  build();
  randomize(rng);
}

void NeuralNet::build() {
  if (topology.size() < 2)
    throw std::invalid_argument("Topology must have at least 2 layers");
  for (int n : topology)
    if (n < 1)
      throw std::invalid_argument("Topology layers must have at least 1 neuron");

  weights.clear();
  biases.clear();
  for (size_t i = 0; i + 1 < topology.size(); ++i) {
    weights.push_back(Matrix(topology[i], topology[i + 1]));
    biases.push_back(Matrix(1, topology[i + 1]));
  }
}

void NeuralNet::randomize(std::mt19937 &rng) {
  for (size_t i = 0; i < weights.size(); ++i) {
    // Xavier uniform keeps activations from saturating tanh at init.
    float limit = std::sqrt(6.0f / (float)(topology[i] + topology[i + 1]));
    std::uniform_real_distribution<float> dist(-limit, limit);
    for (float &w : weights[i].data())
      w = dist(rng);
    for (float &b : biases[i].data())
      b = 0.0f;
  }
}

void NeuralNet::randomize(uint32_t seed) {
  std::mt19937 rng(seed);
  randomize(rng);
}

Matrix NeuralNet::forward(const Matrix &input) const {
  Matrix out = input;
  for (size_t i = 0; i < weights.size(); ++i)
    out = map(tanh_activation, out * weights[i] + biases[i]);
  return out;
}

std::vector<float> NeuralNet::forward(const std::vector<float> &input) const {
  if ((int)input.size() != input_size())
    throw std::invalid_argument("NeuralNet::forward: wrong input size");
  return forward(Matrix(1, input_size(), input)).get_data();
}

void NeuralNet::mutate(std::mt19937 &rng, float rate, float strength) {
  std::normal_distribution<float> noise(0.0f, strength);
  std::uniform_real_distribution<float> chance(0.0f, 1.0f);

  auto mutate_all = [&](std::vector<Matrix> &group) {
    for (Matrix &m : group)
      for (float &v : m.data())
        if (chance(rng) < rate)
          v += noise(rng);
  };
  mutate_all(weights);
  mutate_all(biases);
}

NeuralNet NeuralNet::crossover(const NeuralNet &a, const NeuralNet &b,
                               std::mt19937 &rng) {
  if (a.topology != b.topology)
    throw std::invalid_argument("crossover: parents have different topologies");

  NeuralNet child(a.topology);
  std::uniform_real_distribution<float> chance(0.0f, 1.0f);

  auto mix = [&](std::vector<Matrix> &out, const std::vector<Matrix> &ma,
                 const std::vector<Matrix> &mb) {
    for (size_t i = 0; i < out.size(); ++i) {
      std::vector<float> &dst = out[i].data();
      const std::vector<float> &sa = ma[i].get_data();
      const std::vector<float> &sb = mb[i].get_data();
      for (size_t j = 0; j < dst.size(); ++j)
        dst[j] = chance(rng) < 0.5f ? sa[j] : sb[j];
    }
  };
  mix(child.weights, a.weights, b.weights);
  mix(child.biases, a.biases, b.biases);
  return child;
}

int NeuralNet::gene_count() const {
  int n = 0;
  for (size_t i = 0; i < weights.size(); ++i)
    n += weights[i].size() + biases[i].size();
  return n;
}

std::vector<float> NeuralNet::flatten() const {
  std::vector<float> genes;
  genes.reserve(gene_count());
  for (size_t i = 0; i < weights.size(); ++i) {
    const std::vector<float> &w = weights[i].get_data();
    const std::vector<float> &b = biases[i].get_data();
    genes.insert(genes.end(), w.begin(), w.end());
    genes.insert(genes.end(), b.begin(), b.end());
  }
  return genes;
}

void NeuralNet::unflatten(const std::vector<float> &genes) {
  if ((int)genes.size() != gene_count())
    throw std::invalid_argument("unflatten: gene count mismatch");
  size_t k = 0;
  for (size_t i = 0; i < weights.size(); ++i) {
    for (float &w : weights[i].data())
      w = genes[k++];
    for (float &b : biases[i].data())
      b = genes[k++];
  }
}

void NeuralNet::save(const std::string &path) const {
  std::ofstream out(path, std::ios::binary);
  if (!out)
    throw std::runtime_error("NeuralNet::save: cannot write '" + path + "'");

  out.write(GENOME_MAGIC, 4);
  int32_t layers = (int32_t)topology.size();
  out.write(reinterpret_cast<const char *>(&layers), sizeof(layers));
  for (int n : topology) {
    int32_t v = (int32_t)n;
    out.write(reinterpret_cast<const char *>(&v), sizeof(v));
  }
  std::vector<float> genes = flatten();
  out.write(reinterpret_cast<const char *>(genes.data()),
            (std::streamsize)(genes.size() * sizeof(float)));
}

NeuralNet NeuralNet::load(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("NeuralNet::load: cannot open '" + path + "'");

  char magic[4];
  in.read(magic, 4);
  if (std::memcmp(magic, GENOME_MAGIC, 4) != 0)
    throw std::runtime_error("NeuralNet::load: '" + path + "' is not a genome");

  int32_t layers = 0;
  in.read(reinterpret_cast<char *>(&layers), sizeof(layers));
  if (!in || layers < 2 || layers > 64)
    throw std::runtime_error("NeuralNet::load: bad topology in '" + path + "'");

  std::vector<int> topo((size_t)layers);
  for (int32_t i = 0; i < layers; ++i) {
    int32_t v = 0;
    in.read(reinterpret_cast<char *>(&v), sizeof(v));
    topo[(size_t)i] = v;
  }

  NeuralNet net(topo);
  std::vector<float> genes((size_t)net.gene_count());
  in.read(reinterpret_cast<char *>(genes.data()),
          (std::streamsize)(genes.size() * sizeof(float)));
  if (in.gcount() != (std::streamsize)(genes.size() * sizeof(float)))
    throw std::runtime_error("NeuralNet::load: '" + path + "' is truncated");

  net.unflatten(genes);
  return net;
}
