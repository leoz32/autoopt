#pragma once
#include "maze.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Distance = long long;

struct Fixture {
  int nv, na, nr, nq, stride;
  std::vector<int> offset, to, cost, resource, source, target, net, origin;
};

std::vector<int> ints(std::ifstream& in, size_t n)
{
  static_assert(sizeof(int) == 4, "benchmark file requires a 32-bit int");
  std::vector<int> v(n);
  if (!in.read(reinterpret_cast<char*>(v.data()), n * sizeof(int)))
    throw std::runtime_error("truncated input");
  return v;
}

Fixture read(const char* name)
{
  std::ifstream in(name, std::ios::binary);
  char magic[8];
  if (!in.read(magic, 8) || std::string(magic, 8) != "P2MAZE01")
    throw std::runtime_error("invalid P2MAZE01 fixture");
  const auto h = ints(in, 5);
  if (h[0] < 1 || h[1] < 0 || h[2] < 0 || h[3] < 1 || h[4] < 1)
    throw std::runtime_error("invalid fixture dimensions");
  Fixture f{};
  f.nv=h[0]; f.na=h[1]; f.nr=h[2]; f.nq=h[3]; f.stride=h[4];
  f.offset=ints(in, static_cast<size_t>(f.nv) + 1);
  f.to=ints(in,f.na); f.cost=ints(in,f.na); f.resource=ints(in,f.na);
  f.source=ints(in,f.nq); f.target=ints(in,f.nq); f.net=ints(in,f.nq);
  if (in.peek() != std::ifstream::traits_type::eof() || f.offset[0] != 0 ||
      f.offset.back() != f.na || !std::is_sorted(f.offset.begin(), f.offset.end()))
    throw std::runtime_error("invalid CSR offsets or trailing data");
  f.origin.resize(f.na);
  for (int v = 0; v < f.nv; ++v)
    std::fill(f.origin.begin() + f.offset[v], f.origin.begin() + f.offset[v+1], v);
  for (int a = 0; a < f.na; ++a)
    if (f.to[a] < 0 || f.to[a] >= f.nv || f.resource[a] < 0 ||
        f.resource[a] >= f.nr || f.cost[a] <= 0)
      throw std::runtime_error("invalid arc");
  for (int q = 0; q < f.nq; ++q)
    if (f.source[q] < 0 || f.source[q] >= f.nv || f.target[q] < 0 ||
        f.target[q] >= f.nv || f.net[q] < 0) throw std::runtime_error("invalid query");
  return f;
}

// Reference uses a binary heap and early exits when the target is settled.
// Equal distance selects the earliest incoming CSR arc, matching device ties.
struct Cpu {
  std::vector<Distance> distance;
  std::vector<int> parent, touched, reverse;
  explicit Cpu(int nv) : distance(nv, LLONG_MAX), parent(nv, -1) {}
  Distance search(const Fixture& f, const std::vector<int>& owners, int q)
  {
    for (int v : touched) distance[v] = LLONG_MAX;
    touched.clear();
    reverse.clear();
    using Entry = std::pair<Distance, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    int start = f.source[q], target = f.target[q];
    distance[start] = 0;
    touched.push_back(start);
    queue.emplace(0, start);
    while (!queue.empty()) {
      auto [d, v] = queue.top();
      queue.pop();
      if (distance[v] != d) continue;
      if (v == target) {
        for (; v != start; v = f.origin[parent[v]]) reverse.push_back(parent[v]);
        return d;
      }
      for (int a = f.offset[v]; a < f.offset[v+1]; ++a) {
        const int owner = owners[f.resource[a]], next = f.to[a];
        if (owner != -1 && owner != f.net[q]) continue;
        const Distance value = d + f.cost[a];
        if (value == distance[next]) {
          parent[next] = std::min(parent[next], a);
        } else if (value < distance[next]) {
          if (distance[next] == LLONG_MAX) touched.push_back(next);
          distance[next] = value;
          parent[next] = a;
          queue.emplace(value, next);
        }
      }
    }
    return LLONG_MAX;
  }
};

#ifndef PA2_MAZE_CPU_ONLY
void api(int code)
{
  if (code) throw std::runtime_error("maze API failed, code=" + std::to_string(code));
}

#endif

double elapsed(Clock::time_point start)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(std::vector<double> xs)
{
  std::sort(xs.begin(), xs.end());
  return (xs[(xs.size()-1)/2] + xs[xs.size()/2]) * 0.5;
}

}
