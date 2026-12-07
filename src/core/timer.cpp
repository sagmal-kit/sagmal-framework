// The host timers and the run context (docs/architecture.md, 10.6 and 10.8).

#include "sagmal/core/timer.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/names.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/timing.hpp"
#include "sagmal/core/run_context.hpp"

namespace sagmal {

namespace {

// The scope of the run on this thread. No value: no run is active.
constinit thread_local const TimingScope* active = nullptr;

constexpr std::string_view reserved_counter = "kernel_calls";

}  // namespace

KernelTimer::KernelTimer() {
  if (active == nullptr) {
    throw std::logic_error(
        "KernelTimer: no run is active on this thread; the framework calls each kernel inside a "
        "run");
  }
  KernelRecord& record = *active->record_;
  if (record.depth == 0) {
    record.start = active->clock_->now();
  }
  ++record.depth;
}

KernelTimer::~KernelTimer() {
  if (active == nullptr) {
    return;
  }
  KernelRecord& record = *active->record_;
  --record.depth;
  if (record.depth == 0) {
    record.time += active->clock_->now() - record.start;
    ++record.calls;
  }
}

PhaseTimer::PhaseTimer(RunContext& ctx, std::string_view phase) : ctx_(&ctx) {
  if (!names::is_measure(phase)) {
    throw std::invalid_argument("PhaseTimer: '" + text::ascii_only(phase) +
                                "' is not a valid phase name ([a-z][a-z0-9_]{0,31})");
  }
  std::vector<detail::RunPhase>& phases = ctx_->phases_;
  std::size_t slot = 0;
  while (slot < phases.size() && phases[slot].name != phase) {
    ++slot;
  }
  if (slot == phases.size()) {
    phases.push_back(detail::RunPhase{std::string(phase), std::chrono::nanoseconds{0}, false});
  } else if (phases[slot].open) {
    throw std::logic_error("PhaseTimer: the phase '" + std::string(phase) +
                           "' is already open; the same phase cannot nest");
  }
  slot_ = slot;
  phases[slot_].open = true;
  start_ = ctx_->clock_->now();
}

PhaseTimer::~PhaseTimer() {
  detail::RunPhase& slot = ctx_->phases_[slot_];
  slot.time += ctx_->clock_->now() - start_;
  slot.open = false;
}

RunContext::RunContext(std::uint64_t seed, const Clock& clock) : clock_(&clock), seed_(seed) {}

std::uint64_t RunContext::seed() const noexcept { return seed_; }

void RunContext::count(std::string_view name, std::int64_t value) {
  if (!names::is_measure(name)) {
    throw std::invalid_argument("RunContext::count: '" + text::ascii_only(name) +
                                "' is not a valid counter name ([a-z][a-z0-9_]{0,31})");
  }
  if (name == reserved_counter) {
    throw std::invalid_argument(
        "RunContext::count: the counter name 'kernel_calls' is reserved for the framework");
  }
  for (detail::RunCounter& counter : counters_) {
    if (counter.name == name) {
      const bool too_large =
          value > 0 && counter.value > std::numeric_limits<std::int64_t>::max() - value;
      const bool too_small =
          value < 0 && counter.value < std::numeric_limits<std::int64_t>::min() - value;
      if (too_large || too_small) {
        throw std::overflow_error("RunContext::count: the counter '" + counter.name +
                                  "' leaves the range of int64");
      }
      counter.value += value;
      return;
    }
  }
  counters_.push_back(detail::RunCounter{std::string(name), value});
}

TimingScope::TimingScope(const Clock& clock, KernelRecord& record)
    : clock_(&clock), record_(&record) {
  if (active != nullptr) {
    throw std::logic_error("TimingScope: a run is already active on this thread");
  }
  active = this;
}

TimingScope::~TimingScope() {
  if (active == this) {
    active = nullptr;
  }
}

const std::vector<detail::RunCounter>& RunContextAccess::counters(const RunContext& ctx) noexcept {
  return ctx.counters_;
}

const std::vector<detail::RunPhase>& RunContextAccess::phases(const RunContext& ctx) noexcept {
  return ctx.phases_;
}

}  // namespace sagmal
