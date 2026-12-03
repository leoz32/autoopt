"""Source-only native CPU queue variants. Apply against the separately supplied pinned upstream file."""

from pathlib import Path

INDEXED = r"""
namespace {
struct IndexedFrontier {
  std::vector<FlexWavefrontGrid> payload;
  std::vector<unsigned> order, available;
  bool empty() const { return order.empty(); }
  const FlexWavefrontGrid& top() const { return payload[order.front()]; }
  void cleanup() {
    payload.clear();
    order.clear();
    available.clear();
    payload.reserve(4096);
    order.reserve(4096);
  }
  void push(const FlexWavefrontGrid& v) {
    unsigned i;
    if (available.empty()) { i = payload.size(); payload.push_back(v); }
    else { i = available.back(); available.pop_back(); payload[i] = v; }
    order.push_back(i);
    std::push_heap(order.begin(), order.end(), [this](unsigned a, unsigned b) {
      return payload[a] < payload[b];
    });
  }
  void pop() {
    std::pop_heap(order.begin(), order.end(), [this](unsigned a, unsigned b) {
      return payload[a] < payload[b];
    });
    available.push_back(order.back());
    order.pop_back();
  }
};
thread_local IndexedFrontier active_frontier;
}
"""

RETAIN = r"""
namespace {
struct RetainedFrontier : std::priority_queue<FlexWavefrontGrid> {
  void cleanup() { this->c.clear(); this->c.reserve(4096); }
};
thread_local RetainedFrontier active_frontier;
}
"""


def rewrite(source, variant):
    if (
        source.count("namespace drt {") != 1
        or source.count("wavefront_.cleanup();") != 1
    ):
        raise ValueError("requires the pinned unmodified CPU source")
    if variant not in ("baseline", "retain", "indexed", "early", "retain-early"):
        raise ValueError("unknown source variant")
    if variant in ("retain", "indexed", "retain-early"):
        implementation = INDEXED if variant == "indexed" else RETAIN
        source = source.replace(
            "namespace drt {", "namespace drt {\n" + implementation
        ).replace("wavefront_.", "active_frontier.")
    if variant in ("early", "retain-early"):
        # Reverse only surviving edges. Reverse() returns the direction toward the predecessor.
        old = "  bool hg = hasEdge(gridX, gridY, gridZ, dir);"
        new = "  if (!hasEdge(gridX, gridY, gridZ, dir)) return false;"
        if source.count(old) != 1:
            raise ValueError("unexpected edge test")
        source = source.replace(old, new).replace(
            "  if (!hg || isSrc(gridX, gridY, gridZ)",
            "  if (isSrc(gridX, gridY, gridZ)",
        )
        source = source.replace(
            "  if (isSrc(gridX, gridY, gridZ)\n      || (getPrevAstarNodeDir",
            "  if (currGrid.getLastDir() == dir || isSrc(gridX, gridY, gridZ)\n      || (getPrevAstarNodeDir",
        )
        source = source.replace(
            " != frDirEnum::UNKNOWN)\n      ||  // comment out for non-buffer enablement\n      currGrid.getLastDir() == dir) {",
            " != frDirEnum::UNKNOWN)) {",
        )
    return source


if __name__ == "__main__":
    import eda_worker as native

    source = (native.DRT / "dr/FlexGridGraph_maze.cpp").read_text()
    for variant in ("retain", "early", "indexed", "retain-early"):
        out = Path(variant)
        out.mkdir(exist_ok=True)
        file = out / "maze.cpp"
        file.write_text(rewrite(source, variant))
        print(variant, native.sha(native.build(out, file)), flush=True)
