#include "sagmal/core/internal/defaults.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

namespace sagmal {

namespace {

// The one table of the names of each enum. The parser of the runner and the
// CSV use the same names. The CSV column mode has only seq and kokkos, and
// the column backend also has the name none for a sequential run (ADR-004,
// point 3). This table does not contain none.
constexpr std::array<std::pair<Mode, std::string_view>, 3> mode_names{{
    {Mode::seq, "seq"},
    {Mode::kokkos, "kokkos"},
    {Mode::all, "all"},
}};

constexpr std::array<std::pair<Backend, std::string_view>, 4> backend_names{{
    {Backend::automatic, "auto"},
    {Backend::serial, "Serial"},
    {Backend::openmp, "OpenMP"},
    {Backend::cuda, "Cuda"},
}};

template <class Enum, std::size_t N>
std::string_view name_of(const std::array<std::pair<Enum, std::string_view>, N>& table,
                         Enum value) noexcept {
  for (const auto& [key, name] : table) {
    if (key == value) {
      return name;
    }
  }
  return {};
}

template <class Enum, std::size_t N>
std::optional<Enum> value_of(const std::array<std::pair<Enum, std::string_view>, N>& table,
                             std::string_view text) noexcept {
  const auto* const entry = std::find_if(table.begin(), table.end(),
                                         [&](const auto& item) { return item.second == text; });
  if (entry == table.end()) {
    return std::nullopt;
  }
  return entry->first;
}

}  // namespace

std::string_view mode_name(Mode mode) noexcept { return name_of(mode_names, mode); }

std::string_view backend_name(Backend backend) noexcept { return name_of(backend_names, backend); }

std::optional<Mode> mode_from_name(std::string_view text) noexcept {
  return value_of(mode_names, text);
}

std::optional<Backend> backend_from_name(std::string_view text) noexcept {
  return value_of(backend_names, text);
}

}  // namespace sagmal
