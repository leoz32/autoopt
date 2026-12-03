#include <tuple>

// Build an incoming-arc CSR. A full reverse Dijkstra from each distinct target
// supplies admissible distances when dynamic owners remove arcs. Use the lower
// bound to order forward searches. Break equal f=g+h by smaller g so that all
// equally optimal predecessors are processed before the target is settled.
struct Candidate : Cpu {
  using Cpu::Cpu;
  std::vector<int> targets;
  std::vector<std::vector<Distance>> potential;

  void prepare(const Fixture& f) {
    std::vector<int> offsets(f.nv+1,0), incoming(f.na);
    for (auto dest : f.to) ++offsets[dest+1];
    for (int v = 0; v < f.nv; ++v) offsets[v+1] += offsets[v];
    auto cursor = offsets;
    for (int arc = 0; arc < f.na; ++arc) incoming[cursor[f.to[arc]]++] = arc;
    for (int target : f.target) {
      if (std::find(targets.begin(),targets.end(),target) != targets.end()) continue;
      targets.push_back(target);
      auto& h = potential.emplace_back(f.nv,LLONG_MAX);
      h[target] = 0;
      RadixQueue queue;
      queue.emplace(0,target);
      while (!queue.empty()) {
        auto [distance,node] = queue.top();
        queue.pop();
        if (distance != h[node]) continue;
        for (int i=offsets[node]; i<offsets[node+1]; ++i) {
          int arc=incoming[i], prev=f.origin[arc];
          const Distance tentative=distance+f.cost[arc];
          if (tentative < h[prev]) {
            h[prev]=tentative;
            queue.emplace(tentative,prev);
          }
        }
      }
    }
  }

  Distance search(const Fixture& f,const std::vector<int>& owners,int q) {
    using State=std::tuple<Distance,Distance,int>;
    std::priority_queue<State,std::vector<State>,std::greater<State>> queue;
    const int src=f.source[q], dst=f.target[q];
    const auto& h=potential[std::find(targets.begin(),targets.end(),dst)-targets.begin()];
    for (int v:touched) distance[v]=LLONG_MAX;
    touched.clear();
    reverse.clear();
    if (h[src]==LLONG_MAX) return LLONG_MAX;
    distance[src]=0;
    touched.push_back(src);
    queue.emplace(h[src],0,src);
    while (!queue.empty()) {
      auto [estimate,g,v]=queue.top();
      queue.pop();
      if (g!=distance[v]) continue;
      if (v==dst) {
        for (;v!=src;v=f.origin[parent[v]]) reverse.push_back(parent[v]);
        return g;
      }
      for (int arc=f.offset[v];arc<f.offset[v+1];++arc) {
        const int next=f.to[arc], owner=owners[f.resource[arc]];
        if ((owner!=-1 && owner!=f.net[q]) || h[next]==LLONG_MAX) continue;
        const Distance next_g=g+f.cost[arc];
        if (next_g==distance[next]) {
          parent[next]=std::min(parent[next],arc);
        } else if (next_g<distance[next]) {
          if (distance[next]==LLONG_MAX) touched.push_back(next);
          distance[next]=next_g;
          parent[next]=arc;
          queue.emplace(next_g+h[next],next_g,next);
        }
      }
    }
    return LLONG_MAX;
  }
};
