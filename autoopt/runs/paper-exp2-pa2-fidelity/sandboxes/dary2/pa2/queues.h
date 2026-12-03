#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

using Entry = std::pair<long long, int>;

// Dijkstra inserts nonnegative keys no smaller than the last extracted key.
// Redistribute only the first nonempty bucket when the current key is exhausted.
class RadixQueue {
  std::array<std::vector<Entry>, 65> buckets_;
  unsigned long long last_ = 0;
  std::size_t size_ = 0;

  unsigned bucket(long long distance) const {
    const auto difference = static_cast<unsigned long long>(distance) ^ last_;
    return difference ? 64u - static_cast<unsigned>(__builtin_clzll(difference)) : 0u;
  }

 public:
  bool empty() const { return size_ == 0; }

  void clear() {
    for (auto& entries : buckets_) entries.clear();
    last_ = 0;
    size_ = 0;
  }

  void emplace(long long distance, int vertex) {
    buckets_[bucket(distance)].emplace_back(distance, vertex);
    ++size_;
  }

  Entry top() {
    if (buckets_[0].empty()) {
      std::size_t index = 1;
      while (buckets_[index].empty()) ++index;
      auto& entries = buckets_[index];
      last_ = static_cast<unsigned long long>(std::min_element(
          entries.begin(), entries.end(),
          [](const Entry& a, const Entry& b) { return a.first < b.first; })->first);
      for (const auto& entry : entries) buckets_[bucket(entry.first)].push_back(entry);
      entries.clear();
    }
    return buckets_[0].back();
  }

  void pop() {
    buckets_[0].pop_back();
    --size_;
  }
};

template <std::size_t Arity>
class DaryQueue {
  static_assert(Arity >= 2);
  std::vector<Entry> entries_;

 public:
  bool empty() const { return entries_.empty(); }
  void clear() { entries_.clear(); }
  Entry top() const { return entries_.front(); }

  void emplace(long long distance, int vertex) {
    Entry entry{distance, vertex};
    std::size_t i = entries_.size();
    entries_.push_back(entry);
    while (i > 0) {
      const std::size_t parent = (i - 1) / Arity;
      if (entries_[parent] <= entry) break;
      entries_[i] = entries_[parent];
      i = parent;
    }
    entries_[i] = entry;
  }

  void pop() {
    const Entry last = entries_.back();
    entries_.pop_back();
    if (entries_.empty()) return;
    std::size_t i = 0;
    while (Arity * i + 1 < entries_.size()) {
      const std::size_t first = Arity * i + 1;
      const std::size_t end = std::min(first + Arity, entries_.size());
      std::size_t best = first;
      for (std::size_t j = first + 1; j < end; ++j)
        if (entries_[j] < entries_[best]) best = j;
      if (last <= entries_[best]) break;
      entries_[i] = entries_[best];
      i = best;
    }
    entries_[i] = last;
  }
};
