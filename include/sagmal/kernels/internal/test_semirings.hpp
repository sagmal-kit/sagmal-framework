// The descriptors of the five test semirings of K1 (docs/architecture.md,
// 13.5, 13.14 and 13.17), and the mask keys (13.16, 13.20). The compiled code
// of the kernel module uses these descriptors, not the semiring types. No
// Kokkos.

#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"

namespace sagmal::spmv {

// The value kinds of 13.21 have a shared form for K1 and K2 (kernel_check.hpp;
// architecture 15.1.3, DC9.1-8).
using kernels::ValueKind;
using kernels::vector_kind_of;

struct TestSemiringInfo {
  std::string_view key;  // "plus-times", ... (13.14)
  ValueKind kind;
  int words;           // 1 or 2 words for each value
  bool matrix_values;  // the semiring reads A.value(k)
  std::array<std::uint64_t, 2> zero_words, prefill_words;
};

// The five, in case order (13.14).
[[nodiscard]] std::span<const TestSemiringInfo> test_semirings();

// The descriptor with this key; nullptr for another key.
[[nodiscard]] const TestSemiringInfo* find_test_semiring(std::string_view key) noexcept;

// The kind of the vector x of the semiring: real for plus-times and
// plus-second, int for min-second and max-weight-index, int-int for
// max-second-pair (13.15).
[[nodiscard]] VectorKind x_kind_of(const TestSemiringInfo& semiring) noexcept;

// The masks of the cases on a graph, in case order (13.16).
inline constexpr std::array<std::string_view, 2> graph_masks{"none", "random"};
// All masks of the small cases (13.20).
inline constexpr std::array<std::string_view, 5> small_case_masks{"none", "random", "zeros", "ones",
                                                                  "values"};

// True if the key is one of small_case_masks.
[[nodiscard]] bool is_mask_key(std::string_view key) noexcept;

}  // namespace sagmal::spmv
