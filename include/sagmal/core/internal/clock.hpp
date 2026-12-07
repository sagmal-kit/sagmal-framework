// The clock behind an interface (docs/architecture.md, section 3). Tests
// give a fake clock.

#pragma once

#include <chrono>

namespace sagmal {

class Clock {
 public:
  virtual ~Clock() = default;
  // A monotonic time.
  [[nodiscard]] virtual std::chrono::nanoseconds now() const noexcept = 0;
};

// std::chrono::steady_clock.
class SteadyClock final : public Clock {
 public:
  [[nodiscard]] std::chrono::nanoseconds now() const noexcept override;
};

}  // namespace sagmal
