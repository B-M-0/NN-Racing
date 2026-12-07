#include "track.h"
#include "mca_markers.h"
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstdint> 

namespace {
constexpr char MASK_MAGIC[4] = {'N', 'N', 'T', 'M'};
constexpr float DEG_TO_RAD = 3.14159265358979323846f / 180.0f;
} // namespace

Track::Track(const std::string &mask_path, const std::string &data_path) {
  load_mask(mask_path);
  load_data(data_path);
}

void Track::load_mask(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Track: cannot open mask file '" + path +
                             "'. Run python_env/export_track.py first.");

  char magic[4];
  in.read(magic, 4);
  if (std::memcmp(magic, MASK_MAGIC, 4) != 0)
    throw std::runtime_error("Track: '" + path + "' is not an NNTM mask file.");

  int32_t w = 0, h = 0;
  in.read(reinterpret_cast<char *>(&w), sizeof(w));
  in.read(reinterpret_cast<char *>(&h), sizeof(h));
  if (!in || w <= 0 || h <= 0)
    throw std::runtime_error("Track: bad mask dimensions in '" + path + "'.");

  width = w;
  height = h;
  wall.resize((size_t)w * h);
  in.read(reinterpret_cast<char *>(wall.data()), (std::streamsize)wall.size());
  if (in.gcount() != (std::streamsize)wall.size())
    throw std::runtime_error("Track: mask file '" + path + "' is truncated.");
}

void Track::load_data(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("Track: cannot open track data '" + path + "'.");

  auto parse_point = [](const std::string &s) {
    size_t comma = s.find(',');
    if (comma == std::string::npos)
      throw std::runtime_error("Track: malformed point '" + s + "'.");
    return Vec2(std::stof(s.substr(0, comma)), std::stof(s.substr(comma + 1)));
  };

  std::string line;
  if (!std::getline(in, line))
    throw std::runtime_error("Track: '" + path + "' is empty.");
  spawn = parse_point(line);

  while (std::getline(in, line)) {
    if (line.empty())
      continue;
    size_t bar = line.find('|');
    if (bar == std::string::npos)
      continue;
    checkpoints.push_back(
        {parse_point(line.substr(0, bar)), parse_point(line.substr(bar + 1))});
  }

  if (checkpoints.empty())
    throw std::runtime_error("Track: no checkpoints in '" + path +
                             "'. Draw some gates with python_env/editor.py.");

  // Face the first gate so the spawn heading stays sane wherever it is placed.
  Vec2 gate = (checkpoints[0].a + checkpoints[0].b) * 0.5f;
  Vec2 d = gate - spawn;
  spawn_angle = std::atan2(-d.y, d.x) / DEG_TO_RAD;
}

float Track::raycast(Vec2 origin, float angle_deg, float max_dist) const {
  float rad = angle_deg * DEG_TO_RAD;
  float dx = std::cos(rad);
  float dy = -std::sin(rad);

  float scale = 65536.0f;
  int32_t sx = (int32_t)(dx * scale);
  int32_t sy = (int32_t)(dy * scale);

  int32_t px = (int32_t)(origin.x * scale);
  int32_t py = (int32_t)(origin.y * scale);
  float dist = 0.0f;
  
  while (dist < max_dist) {
    MCA_BEGIN("raycast_step");
    px += sx;
    py += sy;
    dist += 1.0f;
    if (is_wall(px >> 16 ,py >> 16))
      break;
    MCA_END("raycast_step");
  }
  
  return dist;
}
