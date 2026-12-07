// The fixed seeds of all randomized tests (rules/layer-1/test-discipline.md).
// Each test prints its seed with SCOPED_TRACE("seed=" + std::to_string(seed)).

#pragma once

#include <array>
#include <cstdint>

namespace sagmal::testing {

inline constexpr std::array<std::uint64_t, 12> test_seeds{
    1, 2, 3, 5, 8, 13, 21, 34, 42, 1234567, 4294967297ULL, 18446744073709551615ULL};

}  // namespace sagmal::testing
