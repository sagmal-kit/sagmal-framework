// Tests of derive_seed, Rng and random_permutation with the golden values of
// docs/architecture.md, 12.6.

#include "sagmal/core/internal/random.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/types.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

TEST(Rng, SplitMix64PublishedVectors) {
  Rng zero(0);
  EXPECT_EQ(zero.next(), 0xe220a8397b1dcdafULL);
  EXPECT_EQ(zero.next(), 0x6e789e6aa1b965f4ULL);
  EXPECT_EQ(zero.next(), 0x06c45d188009454fULL);
  Rng other(1234567);
  EXPECT_EQ(other.next(), 6457827717110365317ULL);
  EXPECT_EQ(other.next(), 3203168211198807973ULL);
  EXPECT_EQ(other.next(), 9817491932198370423ULL);
}

TEST(DeriveSeed, Golden) { EXPECT_EQ(derive_seed(1, stream::weights), 0x02d29107d31356e3ULL); }

TEST(DeriveSeed, DependsOnSeedAndName) {
  using namespace std::string_view_literals;
  EXPECT_NE(derive_seed(1, "a"sv), derive_seed(2, "a"sv));
  EXPECT_NE(derive_seed(1, "a"sv), derive_seed(1, "b"sv));
  EXPECT_NE(derive_seed(1, "a"sv), derive_seed(1, "a\0"sv));
  EXPECT_NE(derive_seed(1, stream::weights), derive_seed(1, stream::permute));
}

TEST(Below, RangeAndRoughUniformity) {
  constexpr int draws = 100000;
  constexpr std::uint64_t bound = 10;
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    std::array<int, bound> buckets{};
    for (int i = 0; i < draws; ++i) {
      const std::uint64_t r = rng.below(bound);
      ASSERT_LT(r, bound);
      ++buckets.at(r);
    }
    for (const int count : buckets) {
      EXPECT_GT(count, draws / 10 * 95 / 100);
      EXPECT_LT(count, draws / 10 * 105 / 100);
    }
  }
}

TEST(Below, Deterministic) {
  Rng a(42);
  Rng b(42);
  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(a.below(1000), b.below(1000));
  }
}

TEST(Below, ZeroThrows) {
  Rng rng(1);
  EXPECT_THROW(static_cast<void>(rng.below(0)), std::invalid_argument);
}

TEST(Below, BoundOne) {
  Rng rng(1);
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(rng.below(1), 0U);
  }
}

TEST(Below, LargeBound) {
  Rng rng(3);
  const std::uint64_t bound = (std::uint64_t{1} << 63U) + 1U;
  for (int i = 0; i < 100; ++i) {
    EXPECT_LT(rng.below(bound), bound);
  }
}

TEST(RandomPermutation, IsAPermutationAndDependsOnSeed) {
  constexpr index_t n = 50;
  std::vector<index_t> identity(n);
  std::iota(identity.begin(), identity.end(), 0);
  std::vector<std::vector<index_t>> all;
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    std::vector<index_t> p = random_permutation(n, rng);
    all.push_back(p);
    std::sort(p.begin(), p.end());
    EXPECT_EQ(p, identity);
  }
  for (std::size_t a = 0; a < all.size(); ++a) {
    for (std::size_t b = a + 1; b < all.size(); ++b) {
      EXPECT_NE(all[a], all[b]);
    }
  }
  Rng again(testing::test_seeds[0]);
  EXPECT_EQ(random_permutation(n, again), all[0]);
}

TEST(RandomPermutation, SmallAndInvalidSizes) {
  Rng rng(1);
  EXPECT_TRUE(random_permutation(0, rng).empty());
  EXPECT_EQ(random_permutation(1, rng), std::vector<index_t>{0});
  EXPECT_THROW(static_cast<void>(random_permutation(-1, rng)), std::invalid_argument);
}

}  // namespace
}  // namespace sagmal
