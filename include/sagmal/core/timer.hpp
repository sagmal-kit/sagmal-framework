// The timer lines of student code (docs/architecture.md, 10.6).

#pragma once

#include <chrono>
#include <cstddef>
#include <string_view>

namespace sagmal {

class RunContext;

// The first line of a sequential kernel. It measures the kernel call.
class KernelTimer {
 public:
  // std::logic_error if no run is active on this thread.
  KernelTimer();
  // Only the outermost timer adds its interval and one call.
  ~KernelTimer();
  KernelTimer(const KernelTimer&) = delete;
  KernelTimer& operator=(const KernelTimer&) = delete;
  KernelTimer(KernelTimer&&) = delete;
  KernelTimer& operator=(KernelTimer&&) = delete;
};

// Measures one phase of a sequential graph algorithm.
class PhaseTimer {
 public:
  // std::invalid_argument: the phase name does not follow
  // names::is_measure. std::logic_error: the same phase is open. The
  // constructor makes the slot of the phase, so the destructor never
  // allocates.
  PhaseTimer(RunContext& ctx, std::string_view phase);
  // Adds the interval to the slot of the phase.
  ~PhaseTimer();
  PhaseTimer(const PhaseTimer&) = delete;
  PhaseTimer& operator=(const PhaseTimer&) = delete;
  PhaseTimer(PhaseTimer&&) = delete;
  PhaseTimer& operator=(PhaseTimer&&) = delete;

 private:
  RunContext* ctx_;
  std::size_t slot_ = 0;
  std::chrono::nanoseconds start_{0};
};

}  // namespace sagmal
