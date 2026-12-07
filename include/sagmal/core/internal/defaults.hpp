// The one place for the defaults and limits of the runner options
// (docs/architecture.md, sections 3 and 7).

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace sagmal {

enum class Mode : std::uint8_t { seq, kokkos, all };
enum class Backend : std::uint8_t { automatic, serial, openmp, cuda };

// "seq", "kokkos", "all"
[[nodiscard]] std::string_view mode_name(Mode mode) noexcept;
// "auto", "Serial", "OpenMP", "Cuda"
[[nodiscard]] std::string_view backend_name(Backend backend) noexcept;
// The inverse of mode_name. No value for an unknown name.
[[nodiscard]] std::optional<Mode> mode_from_name(std::string_view text) noexcept;
// The inverse of backend_name (case-sensitive). No value for an unknown name.
[[nodiscard]] std::optional<Backend> backend_from_name(std::string_view text) noexcept;

namespace defaults {
// The reference data of the suite exists for this seed (docs/architecture.md, 11.6).
inline constexpr std::uint64_t seed = 1;
inline constexpr int repetitions = 3;       // provisional
inline constexpr double timeout_s = 600.0;  // provisional; for each worker (ADR-009, point 2)
inline constexpr Mode mode = Mode::all;
inline constexpr Backend backend = Backend::automatic;
// The time between SIGTERM and SIGKILL to a worker (docs/architecture.md, 13.8).
inline constexpr double kill_grace_s = 2.0;
}  // namespace defaults

namespace limits {
inline constexpr int max_threads = 4096;
inline constexpr int max_repetitions = 1000;
inline constexpr double max_timeout_s = 86400.0;
// The bytes of the column message of a row (docs/architecture.md, 13.4).
inline constexpr std::size_t max_message_bytes = 1024;
// The bytes of one line of the worker channel (docs/architecture.md, 13.6).
inline constexpr std::size_t max_channel_line = 1048576;
// The failed cases on the terminal and in the summary (docs/architecture.md, 13.10).
inline constexpr int max_failed_cases_shown = 20;
// The range of --channel (docs/architecture.md, 13.6).
inline constexpr int min_channel_fd = 3;
inline constexpr int max_channel_fd = 1023;
}  // namespace limits

}  // namespace sagmal
