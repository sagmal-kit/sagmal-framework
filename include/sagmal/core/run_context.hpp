// The context of one run of a graph algorithm (docs/architecture.md, 10.8).
// Student code uses it.

#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sagmal {

class Clock;

namespace detail {

struct RunCounter {
  std::string name;
  std::int64_t value = 0;
};

struct RunPhase {
  std::string name;
  std::chrono::nanoseconds time{0};
  bool open = false;
};

}  // namespace detail

// The framework makes one context for each run and gives it to the graph
// algorithm.
class RunContext {
 public:
  RunContext(std::uint64_t seed, const Clock& clock);
  RunContext(const RunContext&) = delete;
  RunContext& operator=(const RunContext&) = delete;
  RunContext(RunContext&&) = delete;
  RunContext& operator=(RunContext&&) = delete;
  ~RunContext() = default;

  // The one seed of the run.
  [[nodiscard]] std::uint64_t seed() const noexcept;

  // Adds value to the counter `name`. std::invalid_argument: the name does
  // not follow names::is_measure, or it is the reserved name "kernel_calls".
  // std::overflow_error: the sum leaves the range of int64.
  void count(std::string_view name, std::int64_t value);

 private:
  friend class PhaseTimer;
  friend struct RunContextAccess;

  const Clock* clock_;
  std::uint64_t seed_;
  std::vector<detail::RunCounter> counters_;  // insertion order
  std::vector<detail::RunPhase> phases_;      // insertion order
};

}  // namespace sagmal
