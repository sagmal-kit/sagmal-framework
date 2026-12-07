// Unit tests of the seed weights (docs/architecture.md, 12.6).

#include "sagmal/core/internal/weights.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "support/seeds.hpp"

namespace {

using sagmal::index_t;
using sagmal::seed_weight;

sagmal::CsrMatrix<sagmal::pattern_t> structure_of(const char* spec) {
  return sagmal::generate(sagmal::parse_generator_spec(spec), 1).form.structure;
}

// The weight of the entry (i, j) of a structure with its weights.
double weight_at(const sagmal::CsrMatrix<sagmal::pattern_t>& structure,
                 const std::vector<double>& weights, index_t i, index_t j) {
  const auto row_ptr = structure.row_ptr();
  const auto col_idx = structure.col_idx();
  for (auto k = row_ptr[static_cast<std::size_t>(i)]; k < row_ptr[static_cast<std::size_t>(i) + 1];
       ++k) {
    if (col_idx[static_cast<std::size_t>(k)] == j) {
      return weights[static_cast<std::size_t>(k)];
    }
  }
  return -1.0;
}

TEST(SeedWeight, Golden) {
  const std::uint64_t stream_seed = sagmal::derive_seed(1, sagmal::stream::weights);
  EXPECT_EQ(sagmal::hash_pair(stream_seed, 0, 1), 0x1a4b4a42932bb1a4ULL);
  EXPECT_EQ(seed_weight(stream_seed, 0, 1), 106.0);
}

TEST(SeedWeight, RangeAndIntegers) {
  for (const std::uint64_t seed : sagmal::testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    const std::uint64_t stream_seed = sagmal::derive_seed(seed, sagmal::stream::weights);
    double low = 2000.0;
    double high = 0.0;
    for (index_t u = 0; u < 60; ++u) {
      for (index_t v = u + 1; v < 60; ++v) {
        const double w = seed_weight(stream_seed, u, v);
        EXPECT_EQ(w, std::floor(w));
        EXPECT_GE(w, 1.0);
        EXPECT_LE(w, 1024.0);
        low = std::min(low, w);
        high = std::max(high, w);
      }
    }
    // 1770 draws from 1..1024 spread over most of the range.
    EXPECT_LT(low, 20.0);
    EXPECT_GT(high, 1000.0);
  }
}

TEST(SeedWeight, SymmetricInPair) {
  const std::uint64_t stream_seed = sagmal::derive_seed(42, sagmal::stream::weights);
  for (index_t u = 0; u < 30; ++u) {
    for (index_t v = 0; v < 30; ++v) {
      EXPECT_EQ(seed_weight(stream_seed, u, v), seed_weight(stream_seed, v, u));
    }
  }
}

TEST(SeedWeights, DependOnSeed) {
  const auto structure = structure_of("complete:n=12");
  const std::vector<double> first = sagmal::seed_weights(structure, 1);
  const std::vector<double> second = sagmal::seed_weights(structure, 2);
  ASSERT_EQ(first.size(), static_cast<std::size_t>(structure.entries()));
  EXPECT_NE(first, second);
  EXPECT_EQ(first, sagmal::seed_weights(structure, 1));
}

TEST(SeedWeights, IndependentOfOtherEdges) {
  const auto path = structure_of("path:n=3");
  const auto complete = structure_of("complete:n=6");
  for (const std::uint64_t seed : sagmal::testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    const auto path_weights = sagmal::seed_weights(path, seed);
    const auto complete_weights = sagmal::seed_weights(complete, seed);
    for (const auto& [i, j] : {std::pair<index_t, index_t>{0, 1}, {1, 2}, {2, 1}}) {
      EXPECT_EQ(weight_at(path, path_weights, i, j), weight_at(complete, complete_weights, i, j));
    }
  }
}

TEST(WithSeedWeights, KeepsStructureAndSymmetry) {
  const sagmal::Graph graph(structure_of("grid:rows=3,cols=4"), {});
  ASSERT_TRUE(graph.symmetric());
  const sagmal::Graph weighted = sagmal::with_seed_weights(graph, 7);
  EXPECT_TRUE(weighted.has_weights());
  EXPECT_TRUE(weighted.symmetric());
  EXPECT_EQ(weighted.vertices(), graph.vertices());
  const auto& a = graph.structure();
  const auto& b = weighted.structure();
  EXPECT_TRUE(
      std::equal(a.row_ptr().begin(), a.row_ptr().end(), b.row_ptr().begin(), b.row_ptr().end()));
  EXPECT_TRUE(
      std::equal(a.col_idx().begin(), a.col_idx().end(), b.col_idx().begin(), b.col_idx().end()));
}

}  // namespace
