// The monotonic clock of the framework (docs/architecture.md, section 3).

#include "sagmal/core/internal/clock.hpp"

#include <chrono>

namespace sagmal {

std::chrono::nanoseconds SteadyClock::now() const noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch());
}

}  // namespace sagmal
