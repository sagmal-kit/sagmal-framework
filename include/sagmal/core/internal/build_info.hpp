// The build data of the framework and the text of --version
// (docs/architecture.md, 13.12; ADR-004, point 3; ADR-006, point 3). The
// build writes the values at each build (cmake/SagmalBuildInfo.cmake), so
// the core includes no Kokkos header.

#pragma once

#include <span>
#include <string>
#include <string_view>

namespace sagmal {

struct BuildInfo {
  std::string version;         // PROJECT_VERSION, for example "0.1.0"
  std::string commit;          // 40 hex digits, with "-dirty"; or "unknown"
  std::string compiler;        // for example "GNU 15.2.0"
  std::string build_type;      // CMAKE_BUILD_TYPE
  std::string kokkos_version;  // Kokkos_VERSION of the CMake configuration
};

// The generated values.
[[nodiscard]] const BuildInfo& build_info() noexcept;

// The text of --version (13.12), one item on each line, with LF after the
// last line. The backends are the names of compiled_backends() (13.1).
[[nodiscard]] std::string version_text(const BuildInfo& info,
                                       std::span<const std::string_view> backends);

// The value of the column schema and of the line "schema" of --version.
inline constexpr int csv_schema = 1;

}  // namespace sagmal
