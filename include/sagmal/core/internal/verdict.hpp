// The verdict of one run (docs/architecture.md, 13.5; ADR-004, point 3).
// The check libraries link only the core, so the verdict types are here.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace sagmal {

enum class Status : std::uint8_t { ok, fail, skip };
enum class Failure : std::uint8_t { none, wrong_result, exception, crash, timeout };

struct Verdict {
  Status status = Status::ok;
  Failure failure = Failure::none;
  std::string message;
};

// "ok", "fail" or "skip": the texts of the column status.
[[nodiscard]] std::string_view status_name(Status status) noexcept;
// The texts of the column failure: empty for Failure::none, else
// "wrong_result", "exception", "crash" or "timeout".
[[nodiscard]] std::string_view failure_name(Failure failure) noexcept;
// The inverse of status_name. No value for another text.
[[nodiscard]] std::optional<Status> status_from_name(std::string_view text) noexcept;
// The inverse of failure_name: the empty text gives Failure::none. No value
// for another text.
[[nodiscard]] std::optional<Failure> failure_from_name(std::string_view text) noexcept;

}  // namespace sagmal
