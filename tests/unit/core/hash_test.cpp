// Tests of mix64, Hash64, canonical_bits, hash_pair and graph_hash with the
// golden values of docs/architecture.md, 12.6.

#include "sagmal/core/internal/hash.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/types.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

CsrMatrix<pattern_t> triangle() { return {3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1}}; }

TEST(Mix64, GoldenValues) {
  EXPECT_EQ(mix64(0), 0U);
  EXPECT_EQ(mix64(1), 0x5692161d100b05e5ULL);
}

TEST(Hash64, ConstexprEqualsRuntime) {
  constexpr std::uint64_t at_compile_time = Hash64(7).add(1).add(2).value();
  Hash64 hash(7);
  hash.add(1);
  hash.add(2);
  EXPECT_EQ(hash.value(), at_compile_time);
}

TEST(Hash64, OrderMatters) {
  EXPECT_NE(Hash64(1).add(1).add(2).value(), Hash64(1).add(2).add(1).value());
}

TEST(Hash64, LengthMatters) {
  const std::uint64_t none = Hash64(1).value();
  const std::uint64_t one = Hash64(1).add(0).value();
  const std::uint64_t two = Hash64(1).add(0).add(0).value();
  EXPECT_NE(none, one);
  EXPECT_NE(one, two);
  EXPECT_NE(none, two);
}

TEST(Hash64, DomainMatters) { EXPECT_NE(Hash64(1).add(5).value(), Hash64(2).add(5).value()); }

TEST(Hash64, AddBytesPaddingAndLength) {
  using namespace std::string_view_literals;
  const auto bytes = [](std::string_view text) { return Hash64(1).add_bytes(text).value(); };
  EXPECT_NE(bytes("a"sv), bytes("a\0"sv));
  EXPECT_NE(bytes(""sv), bytes("\0"sv));
  EXPECT_NE(bytes("12345678"sv), bytes("123456789"sv));
  // The bytes are read as little-endian words, then the length is added.
  EXPECT_EQ(bytes("ab"sv), Hash64(1).add(0x6261U).add(2).value());
}

TEST(CanonicalBits, ZerosEqualNaNCanonical) {
  EXPECT_EQ(canonical_bits(0.0), 0U);
  EXPECT_EQ(canonical_bits(-0.0), 0U);
  EXPECT_EQ(canonical_bits(std::numeric_limits<double>::quiet_NaN()), 0x7FF8000000000000ULL);
  EXPECT_EQ(canonical_bits(-std::numeric_limits<double>::quiet_NaN()), 0x7FF8000000000000ULL);
  EXPECT_EQ(canonical_bits(1.0), 0x3FF0000000000000ULL);
  EXPECT_EQ(canonical_bits(-2.0), 0xC000000000000000ULL);
}

TEST(GraphHash, GoldenValues) {
  const CsrMatrix<pattern_t> empty;
  EXPECT_EQ(graph_hash(empty, {}), 0x028b7dc0f13f6f48ULL);
  const CsrMatrix<pattern_t> path(2, 2, {0, 1, 2}, {1, 0});
  EXPECT_EQ(graph_hash(path, {}), 0xb7c3dba2f92c1c1cULL);
  EXPECT_EQ(graph_hash(triangle(), {}), 0x1ffd722f18ffb733ULL);
  const std::vector<weight_t> values{1, 2, 1, 3, 2, 3};
  EXPECT_EQ(graph_hash(triangle(), values), 0x761751195ec0fb38ULL);
}

// matrix_hash is the graph hash of a matrix with its values (12.6): the
// small kernel cases name their matrix with it (13.22, architecture 15.6.4).
TEST(GraphHash, MatrixHashIsTheGraphHashWithTheValues) {
  const CsrMatrix<weight_t> weighted(3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1}, {1, 2, 1, 3, 2, 3});
  EXPECT_EQ(matrix_hash(weighted), 0x761751195ec0fb38ULL);
  const CsrMatrix<weight_t> empty;
  EXPECT_EQ(matrix_hash(empty), graph_hash(CsrMatrix<pattern_t>{}, {}));
}

TEST(GraphHash, ChangesWithEachArray) {
  // A matrix with 4 rows and 5 entries: row_ptr {0,2,3,3,5}.
  const std::vector<offset_t> row_ptr{0, 2, 3, 3, 5};
  const std::vector<index_t> col_idx{1, 3, 0, 0, 1};
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    std::vector<weight_t> values(col_idx.size());
    for (auto& v : values) {
      v = static_cast<weight_t>(1 + rng.below(100));
    }
    const CsrMatrix<pattern_t> base(4, 4, row_ptr, col_idx);
    const std::uint64_t base_hash = graph_hash(base, values);
    EXPECT_NE(graph_hash(base, {}), base_hash);  // has_values

    // One value changes.
    std::vector<weight_t> other_values = values;
    other_values[rng.below(other_values.size())] += 1.0;
    EXPECT_NE(graph_hash(base, other_values), base_hash);

    // One column changes: row 0 has {1, 3}; {1, 2} stays sorted.
    std::vector<index_t> other_cols = col_idx;
    other_cols[1] = 2;
    EXPECT_NE(graph_hash(CsrMatrix<pattern_t>(4, 4, row_ptr, other_cols), values), base_hash);

    // One row offset changes: row_ptr {0,2,2,3,5} with col_idx {1,3,0,0,1}.
    std::vector<offset_t> other_ptr = row_ptr;
    other_ptr[2] = 2;
    other_ptr[3] = 3;
    EXPECT_NE(graph_hash(CsrMatrix<pattern_t>(4, 4, other_ptr, col_idx), values), base_hash);
  }
}

TEST(HashPair, OrderMatters) {
  EXPECT_NE(hash_pair(1, 2, 3), hash_pair(1, 3, 2));
  EXPECT_NE(hash_pair(1, 2, 3), hash_pair(2, 2, 3));
  EXPECT_EQ(hash_pair(1, 2, 3), Hash64(hash_domain::pair).add(1).add(2).add(3).value());
}

}  // namespace
}  // namespace sagmal
