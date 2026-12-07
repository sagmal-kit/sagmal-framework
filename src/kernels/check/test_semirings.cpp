// The descriptors of the five test semirings (docs/architecture.md, 13.14 and
// 13.17). The words follow 13.19.

#include "sagmal/kernels/internal/test_semirings.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/vector_file.hpp"

namespace sagmal::spmv {

namespace {

// The word of an integer: two's complement, extended with its sign (13.19).
constexpr std::uint64_t int_word(std::int64_t v) noexcept { return static_cast<std::uint64_t>(v); }

constexpr std::int64_t int32_max = 2147483647;
constexpr std::int64_t int32_min = -2147483647 - 1;
constexpr std::int64_t int64_max = 9223372036854775807LL;
constexpr std::int64_t int64_min = -9223372036854775807LL - 1;
constexpr double lowest_double = -1.7976931348623157e308;  // -DBL_MAX

std::array<TestSemiringInfo, 5> make_semirings() {
  const std::uint64_t real_zero = canonical_bits(0.0);
  const std::uint64_t real_half = canonical_bits(0.5);  // the sentinel of 13.17
  return {{
      {"plus-times", ValueKind::real, 1, true, {real_zero, 0}, {real_half, 0}},
      {"plus-second", ValueKind::real, 1, false, {real_zero, 0}, {real_half, 0}},
      {"min-second",
       ValueKind::integer,
       1,
       false,
       {int_word(int32_max), 0},
       {int_word(int32_min), 0}},
      {"max-second-pair",
       ValueKind::int_int,
       2,
       false,
       {int_word(int64_min), int_word(int32_min)},
       {int_word(int64_max), 0}},
      {"max-weight-index",
       ValueKind::real_int,
       2,
       true,
       {canonical_bits(lowest_double), int_word(int32_min)},
       {canonical_bits(2048.5), 0}},
  }};
}

}  // namespace

std::span<const TestSemiringInfo> test_semirings() {
  static const std::array<TestSemiringInfo, 5> semirings = make_semirings();
  return semirings;
}

const TestSemiringInfo* find_test_semiring(std::string_view key) noexcept {
  for (const TestSemiringInfo& semiring : test_semirings()) {
    if (semiring.key == key) {
      return &semiring;
    }
  }
  return nullptr;
}

VectorKind x_kind_of(const TestSemiringInfo& semiring) noexcept {
  switch (semiring.kind) {
    case ValueKind::real:
      return VectorKind::real;  // plus-times, plus-second
    case ValueKind::integer:
      return VectorKind::integer;  // min-second
    case ValueKind::int_int:
      return VectorKind::int_int;  // max-second-pair
    case ValueKind::real_int:
      return VectorKind::integer;  // max-weight-index: x is an index
  }
  return VectorKind::real;
}

bool is_mask_key(std::string_view key) noexcept {
  return std::find(small_case_masks.begin(), small_case_masks.end(), key) != small_case_masks.end();
}

}  // namespace sagmal::spmv
