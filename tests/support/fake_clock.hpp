// A clock for the tests: the test sets the time (design-patterns.md,
// dependency injection).

#pragma once

#include <chrono>

#include "sagmal/core/internal/clock.hpp"

namespace sagmal::testing {

class FakeClock final : public Clock {
 public:
  [[nodiscard]] std::chrono::nanoseconds now() const noexcept override { return now_; }

  void set(std::chrono::nanoseconds time) noexcept { now_ = time; }
  void advance(std::chrono::nanoseconds step) noexcept { now_ += step; }

 private:
  std::chrono::nanoseconds now_{0};
};

}  // namespace sagmal::testing
