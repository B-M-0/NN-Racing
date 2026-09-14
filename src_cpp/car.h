#ifndef CAR_H
#define CAR_H

#include "track.h"
#include "vec2.h"
#include <vector>

// Physics constants. Defaults reproduce the original pygame prototype.
struct CarConfig {
  float body_length = 20.0f;
  float body_width = 10.0f;

  float accel_scale = 0.15f;
  float friction = 0.96f;
  float max_speed = 5.0f;
  float min_speed = -2.0f;
  float steer_scale = 5.0f; // degrees per tick at full lock
  float bounce = -0.5f;     // speed multiplier on wall contact

  int sensor_count = 5;
  float sensor_fov = 180.0f; // total spread, centred on the car's heading
  float sensor_range = 200.0f;

  float checkpoint_radius = 15.0f;

  int input_size() const { return sensor_count + 1; }
  float sensor_angle(int i) const;
};

class Car {
public:
  Vec2 pos;
  float angle = 0.0f; // degrees, counter-clockwise, 0 = +x
  float speed = 0.0f;

  bool alive = true;
  bool collided = false;
  int ticks = 0;
  int stall_ticks = 0;

  int cp_index = 0;   // gate the car is currently driving towards
  int cp_passed = 0;  // gates cleared, accumulating across laps
  int laps = 0;
  float fitness = 0.0f;

  std::vector<float> sensors;       // normalised 0..1, network input
  std::vector<Vec2> sensor_points;  // world-space ray ends, for rendering

  void reset(const Track &track, const CarConfig &cfg);

  // accel and steer are the network outputs, each in -1..1.
  void step(const Track &track, const CarConfig &cfg, float accel, float steer);

  void sense(const Track &track, const CarConfig &cfg);

  // Fills `out` with the network input vector: sensors + normalised speed.
  void observe(const CarConfig &cfg, std::vector<float> &out) const;

  // Gates cleared plus the fraction of the way to the next one.
  float progress(const Track &track, const CarConfig &cfg) const;

  // Body outline in world space, for rendering and collision.
  void corners(const CarConfig &cfg, Vec2 out[4]) const;

private:
  float gate_entry_dist = 1.0f; // distance to the current gate when it became current
  bool hits_wall(const Track &track, const CarConfig &cfg) const;
  float dist_to_gate(const Track &track) const;
};

#endif // CAR_H
