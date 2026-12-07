// The texts of the verdict (docs/architecture.md, 13.5; ADR-004, point 3).

#include "sagmal/core/internal/verdict.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>

namespace sagmal {

namespace {

constexpr std::array<std::string_view, 3> status_names{"ok", "fail", "skip"};
constexpr std::array<std::string_view, 5> failure_names{"", "wrong_result", "exception", "crash",
                                                        "timeout"};

}  // namespace

std::string_view status_name(Status status) noexcept {
  return status_names[static_cast<std::size_t>(status)];
}

std::string_view failure_name(Failure failure) noexcept {
  return failure_names[static_cast<std::size_t>(failure)];
}

std::optional<Status> status_from_name(std::string_view text) noexcept {
  for (std::size_t k = 0; k < status_names.size(); ++k) {
    if (status_names[k] == text) {
      return static_cast<Status>(k);
    }
  }
  return std::nullopt;
}

std::optional<Failure> failure_from_name(std::string_view text) noexcept {
  for (std::size_t k = 0; k < failure_names.size(); ++k) {
    if (failure_names[k] == text) {
      return static_cast<Failure>(k);
    }
  }
  return std::nullopt;
}

}  // namespace sagmal
