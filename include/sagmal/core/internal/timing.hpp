// The framework side of the timers (docs/architecture.md, 10.6 and 10.8).

#pragma once

#include <chrono>
#include <cstdint>
#include <vector>

#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/run_context.hpp"

namespace sagmal {

// A duration in seconds, for the time columns of a row (13.7).
[[nodiscard]] inline double seconds(std::chrono::nanoseconds time) noexcept {
  return std::chrono::duration<double>(time).count();
}

// The kernel time and the kernel calls of one run.
struct KernelRecord {
  std::chrono::nanoseconds time{0};  // kernel_time_s
  std::int64_t calls = 0;            // c_kernel_calls
  int depth = 0;
  std::chrono::nanoseconds start{0};
};

// The active record of one run on this thread. The driver puts one scope
// around each run (docs/architecture.md, 13.4).
class TimingScope {
 public:
  // std::logic_error if a scope is active on this thread.
  TimingScope(const Clock& clock, KernelRecord& record);
  // Clears the active scope.
  ~TimingScope();
  TimingScope(const TimingScope&) = delete;
  TimingScope& operator=(const TimingScope&) = delete;
  TimingScope(TimingScope&&) = delete;
  TimingScope& operator=(TimingScope&&) = delete;

 private:
  friend class KernelTimer;  // reads the clock and the record of the active scope
  const Clock* clock_;
  KernelRecord* record_;
};

// The framework reads the counters and phases of a run in insertion order.
struct RunContextAccess {
  [[nodiscard]] static const std::vector<detail::RunCounter>& counters(
      const RunContext& ctx) noexcept;
  [[nodiscard]] static const std::vector<detail::RunPhase>& phases(const RunContext& ctx) noexcept;
};

}  // namespace sagmal
