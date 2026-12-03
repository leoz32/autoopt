struct Candidate {
  void prepare(const Fixture&) {}
  std::vector<Distance> distance;
  std::vector<int> parent, touched, reverse;
  explicit Candidate(int nv) : distance(nv, LLONG_MAX), parent(nv, -1) {}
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
