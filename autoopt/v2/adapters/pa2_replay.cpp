// Time only the solver.search() calls in the inner metric. The outer metric
// also includes file input, CSR preparation, allocation, output and commits.
#define PA2_MAZE_CPU_ONLY
#include "bench_fixture.h"
#include "queues.h"
#include "candidate_search.h"
#include <iomanip>
#include <iostream>
#include <tuple>
#include <type_traits>

using Answer = std::tuple<int, Distance, std::vector<int>>;
using Answers = std::vector<Answer>;

struct Measurement {
  Answers answers;
  double search_ms;
  double total_ms;
};

template <class Solver>
Measurement measure(const std::vector<std::string>& files) {
  const auto begin = Clock::now();
  Answers answers;
  double search_ms = 0;
  for (const auto& name : files) {
    const auto f = read(name.c_str());
    Solver s(f.nv);
    if constexpr (std::is_same_v<Solver, Candidate>) s.prepare(f);
    std::vector<int> owners(f.nr, -1);
    for (int q = 0; q < f.nq; ++q) {
      auto search_start = Clock::now();
      const Distance cost = s.search(f, owners, q);
      search_ms += elapsed(search_start);
      int status = GPU_MAZE_ROUTED;
      std::vector<int> path;
      if (cost == LLONG_MAX) status = GPU_MAZE_UNREACHABLE;
      else if (s.reverse.size() > static_cast<std::size_t>(f.stride)) status = GPU_MAZE_PATH_CAPACITY;
      else {
        path.assign(s.reverse.rbegin(), s.reverse.rend());
        for (auto a : path) owners[f.resource[a]] = f.net[q];
      }
      answers.emplace_back(status, cost, std::move(path));
    }
  }
  return {std::move(answers),search_ms,elapsed(begin)};
}

void trace(const Answers& answers, const std::string& filename) {
  std::ofstream file(filename);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  for (const auto& [status, cost, path] : answers) {
    file << status << ' ' << cost;
    for (auto a : path) file << ' ' << a;
    file << '\n';
  }
}

int main(int argc, char** argv) try {
  if (argc < 5) throw std::runtime_error("usage: oracle|candidate reps trace_path files...");
  const std::string mode = argv[1];
  const int reps = std::stoi(argv[2]);
  if ((mode != "candidate" && mode != "oracle") || reps < 1) throw std::runtime_error("bad invocation");
  const std::vector<std::string> files(argv+4,argv+argc);
  Answers expected;
  for (int i = 0; i < reps; ++i) {
    const auto r = mode == "candidate" ? measure<Candidate>(files) : measure<Cpu>(files);
    if (i == 0) {
      expected = std::move(r.answers);
      trace(expected,argv[3]);
    } else if (r.answers != expected) throw std::runtime_error("nondeterministic result");
    std::cout << std::setprecision(10) << r.search_ms << ' ' << r.total_ms << '\n';
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
