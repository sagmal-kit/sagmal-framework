// The forms that a variant supplies (docs/architecture.md, 10.9 and 13.3;
// ADR-010, point 6). Student code uses them.

#pragma once

#include <cstdint>
#include <string_view>

namespace sagmal {

// The bit 1 is the sequential form, the bit 2 the Kokkos form.
enum class Forms : std::uint8_t { seq_only = 1, kokkos_only = 2, seq_and_kokkos = 3 };

inline constexpr Forms seq_only = Forms::seq_only;
inline constexpr Forms kokkos_only = Forms::kokkos_only;
inline constexpr Forms seq_and_kokkos = Forms::seq_and_kokkos;

[[nodiscard]] constexpr bool has_seq(Forms f) noexcept {
  return (static_cast<unsigned>(f) & 1U) != 0U;
}

[[nodiscard]] constexpr bool has_kokkos(Forms f) noexcept {
  return (static_cast<unsigned>(f) & 2U) != 0U;
}

// "seq_only", "kokkos_only" or "seq_and_kokkos": the names in student code.
[[nodiscard]] constexpr std::string_view forms_name(Forms f) noexcept {
  switch (f) {
    case Forms::seq_only:
      return "seq_only";
    case Forms::kokkos_only:
      return "kokkos_only";
    case Forms::seq_and_kokkos:
      return "seq_and_kokkos";
  }
  return "seq_only";
}

}  // namespace sagmal
