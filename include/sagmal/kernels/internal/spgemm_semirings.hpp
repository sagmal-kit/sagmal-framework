// The descriptors of the three test semirings of K2 (docs/architecture.md,
// 15.2.3 and 15.2.5) and the mask keys of the K2 cases (15.3.2, 15.6.1). The
// compiled check code uses these descriptors, not the semiring types, so it
// needs no Kokkos (section 3, rule 2).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "sagmal/kernels/internal/kernel_check.hpp"

namespace sagmal::spgemm {

struct TestSemiringInfo {
  std::string_view key;        // "plus-times", "plus-pair" or "plus-second" (11.3)
  kernels::ValueKind kind;     // real or integer; one word for each value (13.19)
  bool a_values;               // the semiring reads the values of A
  bool b_values;               // the semiring reads the values of B
  std::uint64_t zero_word;     // the word of zero()
  std::uint64_t prefill_word;  // the sentinel of 15.2.5: 0.5, or INT64_MIN for plus-pair
};

// The number of test semirings. The typed driver checks its tuple against it
// with a static_assert (15.2.3).
inline constexpr std::size_t test_semiring_count = 3;

// The three, in the order of 11.3: plus-times, plus-pair, plus-second.
[[nodiscard]] std::span<const TestSemiringInfo> test_semirings();

// The descriptor with this key; nullptr for another key.
[[nodiscard]] const TestSemiringInfo* find_test_semiring(std::string_view key) noexcept;

// The masks of the cases on a graph (15.3.2): "a" is the pattern of A,
// "none" no mask (then the product is R times A).
inline constexpr std::array<std::string_view, 2> graph_masks{"a", "none"};

// One case on a graph: its semiring and its mask (15.3.2).
struct GraphCase {
  std::string_view semiring;
  std::string_view mask;
};

// The four cases on a graph, in the order of 11.4 and 15.3.2. They are not
// each pair of a semiring and a mask: the masked cases use plus-times and
// plus-pair, the cases without a mask plus-second and plus-pair.
inline constexpr std::array<GraphCase, 4> graph_cases{
    {{"plus-times", "a"}, {"plus-pair", "a"}, {"plus-second", "none"}, {"plus-pair", "none"}}};

// All masks of the small cases (15.6.1).
inline constexpr std::array<std::string_view, 5> small_case_masks{"none", "random", "zeros", "ones",
                                                                  "a"};

// True if the key is one of small_case_masks.
[[nodiscard]] bool is_mask_key(std::string_view key) noexcept;

}  // namespace sagmal::spgemm
