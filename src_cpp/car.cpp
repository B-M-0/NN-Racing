#include "car.h"

#include <algorithm>
#include <cmath>

namespace {
constexpr float DEG_TO_RAD = 3.14159265358979323846f / 180.0f;
}

float CarConfig::sensor_angle(int i) const {
  if (sensor_count <= 1)
    return 0.0f;
  return -sensor_fov * 0.5f + sensor_fov * (float)i / (float)(sensor_count - 1);
}

void Car::reset(const Track &track, const CarConfig &cfg) {
  pos = track.get_spawn();
  angle = track.get_spawn_angle();
  speed = 0.0f;

  alive = true;
  collided = false;
  ticks = 0;
  stall_ticks = 0;
  cp_index = 0;
  cp_passed = 0;
  laps = 0;
  fitness = 0.0f;

  sensors.assign(cfg.sensor_count, 0.0f);
  sensor_points.assign(cfg.sensor_count, pos);

  gate_entry_dist = std::max(dist_to_gate(track), 1.0f);
  sense(track, cfg);
}

void Car::corners(const CarConfig &cfg, Vec2 out[4]) const {
  float rad = angle * DEG_TO_RAD;
  float c = std::cos(rad);
  float s = std::sin(rad);
  // Screen space: y grows downward, so the heading is (cos, -sin).
  Vec2 forward(c, -s);
  Vec2 left(-s, -c);

  float hl = cfg.body_length * 0.5f;
  float hw = cfg.body_width * 0.5f;

  out[0] = pos + forward * hl + left * hw;
  out[1] = pos + forward * hl - left * hw;
  out[2] = pos - forward * hl - left * hw;
  out[3] = pos - forward * hl + left * hw;
}

bool Car::hits_wall(const Track &track, const CarConfig &cfg) const {
  Vec2 c[4];
  corners(cfg, c);
  for (int i = 0; i < 4; ++i) {
    if (track.is_wall(c[i]))
      return true;
    // Edge midpoints catch walls thinner than the car's body.
    if (track.is_wall((c[i] + c[(i + 1) % 4]) * 0.5f))
      return true;
  }
  return track.is_wall(pos);
}

float Car::dist_to_gate(const Track &track) const {
  const Checkpoint &cp = track.get_checkpoints()[cp_index];
  return dist_point_to_segment(pos, cp.a, cp.b);
}

void Car::step(const Track &track, const CarConfig &cfg, float accel,
               float steer) {
  if (!alive)
    return;

  Vec2 old_pos = pos;
  float old_angle = angle;

  speed += accel * cfg.accel_scale;
  speed *= cfg.friction;
  speed = std::clamp(speed, cfg.min_speed, cfg.max_speed);

  if (speed != 0.0f) {
    float dir = speed > 0.0f ? 1.0f : -1.0f;
    angle += steer * cfg.steer_scale * dir;
  }

  float rad = angle * DEG_TO_RAD;
  pos.x += std::cos(rad) * speed;
  pos.y -= std::sin(rad) * speed;

  collided = hits_wall(track, cfg);
  if (collided) {
    pos = old_pos;
    angle = old_angle;
    speed *= cfg.bounce;
  }

  if (dist_to_gate(track) < cfg.checkpoint_radius) {
    cp_index = (cp_index + 1) % track.checkpoint_count();
    cp_passed++;
    if (cp_index == 0)
      laps++;
    gate_entry_dist = std::max(dist_to_gate(track), 1.0f);
    stall_ticks = 0;
  } else {
    stall_ticks++;
  }

  ticks++;
  sense(track, cfg);
}

void Car::sense(const Track &track, const CarConfig &cfg) {
  for (int i = 0; i < cfg.sensor_count; ++i) {
    float a = angle + cfg.sensor_angle(i);
    float d = track.raycast(pos, a, cfg.sensor_range);
    sensors[i] = d / cfg.sensor_range;

    float rad = a * DEG_TO_RAD;
    sensor_points[i] = Vec2(pos.x + std::cos(rad) * d, pos.y - std::sin(rad) * d);
  }
}

void Car::observe(const CarConfig &cfg, std::vector<float> &out) const {
  out.resize(cfg.input_size());
  for (int i = 0; i < cfg.sensor_count; ++i)
    out[i] = sensors[i];
  out[cfg.sensor_count] = speed / cfg.max_speed;
}

float Car::progress(const Track &track, const CarConfig &cfg) const {
  float d = dist_to_gate(track);
  float frac = 1.0f - d / gate_entry_dist;
  return (float)cp_passed + std::clamp(frac, 0.0f, 1.0f);
}
