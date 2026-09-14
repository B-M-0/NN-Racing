#ifndef TRACK_H
#define TRACK_H

#include "vec2.h"
#include <cstdint>
#include <string>
#include <vector>

struct Checkpoint {
  Vec2 a;
  Vec2 b;
};

class Track {
public:
  // mask_path: binary occupancy grid written by python_env/export_track.py
  // data_path: spawn + checkpoint gates written by the pygame editor
  Track(const std::string &mask_path, const std::string &data_path);

  int get_width() const { return width; }
  int get_height() const { return height; }

  Vec2 get_spawn() const { return spawn; }
  float get_spawn_angle() const { return spawn_angle; }
  const std::vector<Checkpoint> &get_checkpoints() const { return checkpoints; }
  int checkpoint_count() const { return (int)checkpoints.size(); }

  // Out-of-bounds counts as wall so cars cannot escape the image.
  bool is_wall(int x, int y) const {
    if (x < 0 || y < 0 || x >= width || y >= height)
      return true;
    return wall[(size_t)y * width + x] != 0;
  }

  bool is_wall(Vec2 p) const { return is_wall((int)p.x, (int)p.y); }

  // Distance from origin to the first wall along angle_deg, capped at max_dist.
  float raycast(Vec2 origin, float angle_deg, float max_dist) const;

private:
  int width = 0;
  int height = 0;
  std::vector<uint8_t> wall;
  Vec2 spawn;
  float spawn_angle = 0.0f;
  std::vector<Checkpoint> checkpoints;

  void load_mask(const std::string &path);
  void load_data(const std::string &path);
};

#endif // TRACK_H
