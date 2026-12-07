// The values of one call of the runner. The registry driver uses them, so
// they are in the core (docs/architecture.md, 13.3 and 13.4).

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/graph_source.hpp"

namespace sagmal {

struct RunOptions {
  std::string part;
  std::vector<std::string> variants;  // empty: all variants of the part
  Mode mode = defaults::mode;
  Backend backend = defaults::backend;
  std::optional<int> threads;  // no value: Kokkos decides; the rows record the real number (13.7)
  // A path or a generator spec. No value: a part with small cases runs them
  // (docs/architecture.md, 13.22).
  std::optional<GraphSource> graph;
  std::optional<std::filesystem::path> reference;  // no value: reference_path_for(graph file)
  std::optional<std::string> case_key;             // no value: all cases
  std::vector<std::pair<std::string, std::string>> params;  // --param, in the given order
  int repetitions = defaults::repetitions;
  std::uint64_t seed = defaults::seed;
  double timeout_s = defaults::timeout_s;
  std::optional<std::filesystem::path> csv;         // no value: standard output
  std::optional<std::filesystem::path> result_dir;  // --result-dir (docs/architecture.md, 13.23)
  bool worker = false;
  // --channel: the descriptor of the worker channel (docs/architecture.md,
  // 13.6). No value with --worker: the direct mode.
  std::optional<int> channel;
  friend bool operator==(const RunOptions& lhs, const RunOptions& rhs) = default;
};

}  // namespace sagmal
