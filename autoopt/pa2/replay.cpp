// bench_fixture.h supplies the project's unchanged binary-heap Dijkstra oracle.
// The adapter instantiates CandidateCpu from that same search body, changing
// only the frontier declaration, and optionally its allocation lifetime.
#define PA2_MAZE_CPU_ONLY
#include "bench_fixture.h"
#include "queues.h"
#include "candidate_search.h"
#include <iomanip>
#include <iostream>
#include <tuple>

using QueryResult = std::tuple<int, Distance, std::vector<int>>;
using Output = std::vector<std::vector<QueryResult>>;

struct Run {
  Output output;
  double total_ms;
  double load_ms;
};

template <class Solver>
Run replay(const std::vector<std::string>& files) {
  const auto begin = Clock::now();
  Output output;
  double load_ms = 0;
  for (const auto& file : files) {
    const auto loading = Clock::now();
    const auto fixture = read(file.c_str());
    load_ms += elapsed(loading);
    Solver solver(fixture.nv);
    std::vector<int> owners(fixture.nr, -1);
    auto& results = output.emplace_back();
    for (int q = 0; q < fixture.nq; ++q) {
      const auto distance = solver.search(fixture, owners, q);
      int status = GPU_MAZE_ROUTED;
      std::vector<int> arcs;
      if (distance == LLONG_MAX) {
        status = GPU_MAZE_UNREACHABLE;
      } else if (solver.reverse.size() > static_cast<std::size_t>(fixture.stride)) {
        status = GPU_MAZE_PATH_CAPACITY;
      } else {
        arcs.assign(solver.reverse.rbegin(), solver.reverse.rend());
        for (int a : arcs) owners[fixture.resource[a]] = fixture.net[q];
      }
      results.emplace_back(status, distance, std::move(arcs));
    }
  }
  return {std::move(output), elapsed(begin), load_ms};
}

void write_trace(const char* filename, const Output& output) {
  std::ofstream out(filename);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  for (std::size_t tile = 0; tile < output.size(); ++tile) {
    for (std::size_t q = 0; q < output[tile].size(); ++q) {
      const auto& [status, distance, arcs] = output[tile][q];
      out << tile << ' ' << q << ' ' << status << ' ' << distance;
      for (int a : arcs) out << ' ' << a;
      out << '\n';
    }
  }
}

int main(int argc, char** argv) try {
  if (argc < 5) throw std::runtime_error("expected repetitions, reference flag, trace path and tiles");
  const int repetitions = std::stoi(argv[1]);
  const bool only_reference = std::stoi(argv[2]);
  const std::vector<std::string> files(argv + 4, argv + argc);
  const auto warm = replay<Cpu>(files);
  write_trace(argv[3], warm.output);
  if (!only_reference && replay<CandidateCpu>(files).output != warm.output)
    throw std::runtime_error("ordered paths, costs or status disagree in warmup");
  std::cout << std::setprecision(10);
  for (int rep = 0; rep < repetitions; ++rep) {
    for (int turn = 0; turn < (only_reference ? 1 : 2); ++turn) {
      const bool reference = only_reference || ((rep + turn) % 2 == 0);
      const auto measured = reference ? replay<Cpu>(files) : replay<CandidateCpu>(files);
      if (warm.output != measured.output)
        throw std::runtime_error("ordered paths, costs or status disagree in timed pass");
      std::cout << rep << ' ' << (reference ? "reference" : "candidate") << ' '
                << measured.total_ms << ' ' << measured.load_ms << '\n';
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
