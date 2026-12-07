// The names of the framework phases of a run (docs/architecture.md, 13.4).

#include "sagmal/registry/internal/driver.hpp"

#include <array>
#include <cstddef>
#include <string_view>

namespace sagmal {

std::string_view phase_name(Phase phase) noexcept {
  constexpr std::array<std::string_view, 3> names{"inputs", "transfer", "check"};
  return names[static_cast<std::size_t>(phase)];
}

}  // namespace sagmal
