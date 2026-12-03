struct Candidate {
  void prepare(const Fixture&) {}
  std::vector<Distance> distance;
  std::vector<int> parent, reverse;
  std::vector<unsigned> stamp; unsigned generation = 0;
  explicit Candidate(int nv) : distance(nv, LLONG_MAX), parent(nv, -1), stamp(nv, 0) {}
  Distance search(const Fixture& f, const std::vector<int>& owners, int q)
  {
    if (++generation == 0) { std::fill(stamp.begin(), stamp.end(), 0); generation = 1; }
    reverse.clear();
    using Entry = std::pair<Distance, int>;
    RadixQueue queue;
    int start = f.source[q], target = f.target[q];
    distance[start] = 0;
    stamp[start] = generation;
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
        const auto previous = stamp[next] == generation ? distance[next] : LLONG_MAX;
        if (value == previous) {
          parent[next] = std::min(parent[next], a);
        } else if (value < previous) {
          stamp[next] = generation;
          distance[next] = value;
          parent[next] = a;
          queue.emplace(value, next);
        }
      }
    }
    return LLONG_MAX;
  }
};
