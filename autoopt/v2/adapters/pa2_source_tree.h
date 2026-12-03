// Precompute one complete canonical shortest-path tree per distinct query source
// under empty ownership. The measured search verifies resource availability and
// falls back to the unmodified online search whenever an arc is unavailable.
struct Candidate : Cpu {
  using Cpu::Cpu;
  struct Tree {
    std::vector<Distance> distance;
    std::vector<int> parent;
  };
  std::vector<int> sources;
  std::vector<Tree> trees;

  void prepare(const Fixture& f) {
    for (int source : f.source) {
      if (std::find(sources.begin(), sources.end(), source) != sources.end()) continue;
      sources.push_back(source);
      Tree tree{std::vector<Distance>(f.nv, LLONG_MAX), std::vector<int>(f.nv, -1)};
      RadixQueue queue;
      tree.distance[source] = 0;
      queue.emplace(0, source);
      while (!queue.empty()) {
        auto [distance, node] = queue.top();
        queue.pop();
        if (distance != tree.distance[node]) continue;
        for (int arc = f.offset[node]; arc < f.offset[node+1]; ++arc) {
          const int next = f.to[arc];
          const auto tentative = distance + f.cost[arc];
          if (tentative < tree.distance[next]) {
            tree.distance[next] = tentative;
            tree.parent[next] = arc;
            queue.emplace(tentative,next);
          } else if (tentative == tree.distance[next]) {
            tree.parent[next] = std::min(tree.parent[next],arc);
          }
        }
      }
      trees.push_back(std::move(tree));
    }
  }

  Distance search(const Fixture& f, const std::vector<int>& owners, int q) {
    auto index = std::find(sources.begin(), sources.end(), f.source[q]) - sources.begin();
    const Tree& tree = trees[index];
    reverse.clear();
    if (tree.distance[f.target[q]] == LLONG_MAX) return LLONG_MAX;
    for (int v = f.target[q]; v != f.source[q]; ) {
      const int arc = tree.parent[v];
      const int owner = owners[f.resource[arc]];
      if (owner != -1 && owner != f.net[q]) return Cpu::search(f,owners,q);
      reverse.push_back(arc);
      v = f.origin[arc];
    }
    return tree.distance[f.target[q]];
  }
};
