// The descriptors of the three test semirings of K2 (docs/architecture.md,
// 15.2.3 and 15.2.5). The words follow 13.19.

#include "sagmal/kernels/internal/spgemm_semirings.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

#include "sagmal/core/internal/hash.hpp"

namespace sagmal::spgemm {

namespace {

using kernels::ValueKind;

std::array<TestSemiringInfo, test_semiring_count> make_semirings() {
  const std::uint64_t real_zero = canonical_bits(0.0);
  // The sentinels of 15.2.5: no correct result has them. Each double result
  // is an integer, and each count of plus-pair is 0 or more.
  const std::uint64_t real_half = canonical_bits(0.5);
  const auto int_min = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::min());
  return {{
      {"plus-times", ValueKind::real, true, true, real_zero, real_half},
      {"plus-pair", ValueKind::integer, false, false, 0, int_min},
      {"plus-second", ValueKind::real, false, true, real_zero, real_half},
  }};
}

}  // namespace

std::span<const TestSemiringInfo> test_semirings() {
  static const std::array<TestSemiringInfo, test_semiring_count> semirings = make_semirings();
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

bool is_mask_key(std::string_view key) noexcept {
  return std::find(small_case_masks.begin(), small_case_masks.end(), key) != small_case_masks.end();
}

}  // namespace sagmal::spgemm
