#ifndef VEC2_H
#define VEC2_H

#include <cmath>

struct Vec2 {
  float x = 0.0f;
  float y = 0.0f;

  Vec2() = default;
  Vec2(float x, float y) : x(x), y(y) {}

  Vec2 operator+(const Vec2 &o) const { return {x + o.x, y + o.y}; }
  Vec2 operator-(const Vec2 &o) const { return {x - o.x, y - o.y}; }
  Vec2 operator*(float s) const { return {x * s, y * s}; }

  float dot(const Vec2 &o) const { return x * o.x + y * o.y; }
  float length_squared() const { return x * x + y * y; }
  float length() const { return std::sqrt(length_squared()); }
};

// Shortest distance from point p to the segment ab.
inline float dist_point_to_segment(Vec2 p, Vec2 a, Vec2 b) {
  Vec2 ab = b - a;
  float denom = ab.length_squared();
  if (denom == 0.0f)
    return (p - a).length();
  float t = ab.dot(p - a) / denom;
  t = std::fmax(0.0f, std::fmin(1.0f, t));
  return (p - (a + ab * t)).length();
}

#endif // VEC2_H
