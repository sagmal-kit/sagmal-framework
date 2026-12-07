// The inputs of K2: the group matrix R, the masks of the small cases, the
// product counts and the sentinels (docs/architecture.md, 15.2.3, 15.2.5,
// 15.3.1, 15.3.6 and 15.6.1). The golden values come from a Python model of
// 12.6, 13.15 and 13.19. No test calculates a K2 result: the expected
// counts are fixed, or a triangle count over all triples of vertices
// (15.3.6: a triangle count is public).

#include "sagmal/kernels/internal/spgemm_inputs.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"
#include "support/seeds.hpp"

namespace sagmal::spgemm {
namespace {

using Pattern = CsrMatrix<pattern_t>;

std::vector<offset_t> row_ptr_of(const Pattern& m) {
  return {m.row_ptr().begin(), m.row_ptr().end()};
}

std::vector<index_t> col_idx_of(const Pattern& m) {
  return {m.col_idx().begin(), m.col_idx().end()};
}

// The pattern of an undirected graph from its edge list, both directions.
Pattern undirected(index_t n, const std::vector<std::pair<index_t, index_t>>& edges) {
  std::vector<std::vector<index_t>> rows(static_cast<std::size_t>(n));
  for (const auto& [u, v] : edges) {
    rows[static_cast<std::size_t>(u)].push_back(v);
    rows[static_cast<std::size_t>(v)].push_back(u);
  }
  std::vector<offset_t> row_ptr{0};
  std::vector<index_t> col_idx;
  for (auto& row : rows) {
    std::sort(row.begin(), row.end());
    col_idx.insert(col_idx.end(), row.begin(), row.end());
    row_ptr.push_back(static_cast<offset_t>(col_idx.size()));
  }
  return {n, n, std::move(row_ptr), std::move(col_idx)};
}

Pattern complete_graph(index_t n) {
  std::vector<std::pair<index_t, index_t>> edges;
  for (index_t u = 0; u < n; ++u) {
    for (index_t v = u + 1; v < n; ++v) {
      edges.emplace_back(u, v);
    }
  }
  return undirected(n, edges);
}

// --- Descriptors and sentinels (15.2.3, 15.2.5) ---------------------------

TEST(SpgemmSemirings, ThreeInCaseOrder) {
  const auto all = test_semirings();
  ASSERT_EQ(all.size(), test_semiring_count);
  EXPECT_EQ(all[0].key, "plus-times");
  EXPECT_EQ(all[1].key, "plus-pair");
  EXPECT_EQ(all[2].key, "plus-second");
  EXPECT_EQ(find_test_semiring("plus-pair"), &all[1]);
  EXPECT_EQ(find_test_semiring("min-second"), nullptr);
}

TEST(SpgemmSemirings, KindsAndValueSides) {
  const auto all = test_semirings();
  EXPECT_EQ(all[0].kind, kernels::ValueKind::real);
  EXPECT_TRUE(all[0].a_values);
  EXPECT_TRUE(all[0].b_values);
  EXPECT_EQ(all[1].kind, kernels::ValueKind::integer);
  EXPECT_FALSE(all[1].a_values);
  EXPECT_FALSE(all[1].b_values);
  EXPECT_EQ(all[2].kind, kernels::ValueKind::real);
  EXPECT_FALSE(all[2].a_values);
  EXPECT_TRUE(all[2].b_values);
  for (const TestSemiringInfo& s : all) {
    EXPECT_EQ(s.zero_word, 0U) << s.key;  // zero() is 0 in all three (15.2.3)
  }
}

// No correct result has the sentinel (15.2.5): each double result is an
// integer, and each count of plus-pair is 0 or more.
TEST(SpgemmSemirings, SentinelsAreOutsideTheValueRanges) {
  for (const TestSemiringInfo& s : test_semirings()) {
    SCOPED_TRACE(std::string(s.key));
    if (s.kind == kernels::ValueKind::real) {
      const double sentinel = double_of_bits(s.prefill_word);
      EXPECT_EQ(sentinel, 0.5);
      EXPECT_NE(sentinel, std::floor(sentinel));
    } else {
      EXPECT_EQ(static_cast<std::int64_t>(s.prefill_word),
                std::numeric_limits<std::int64_t>::min());
      EXPECT_LT(static_cast<std::int64_t>(s.prefill_word), 0);
    }
  }
}

TEST(SpgemmSemirings, MaskKeysAndGraphCases) {
  EXPECT_TRUE(is_mask_key("a"));
  EXPECT_TRUE(is_mask_key("ones"));
  EXPECT_FALSE(is_mask_key("values"));
  ASSERT_EQ(graph_cases.size(), 4U);
  EXPECT_EQ(graph_cases[0].semiring, "plus-times");
  EXPECT_EQ(graph_cases[0].mask, "a");
  EXPECT_EQ(graph_cases[1].semiring, "plus-pair");
  EXPECT_EQ(graph_cases[1].mask, "a");
  EXPECT_EQ(graph_cases[2].semiring, "plus-second");
  EXPECT_EQ(graph_cases[2].mask, "none");
  EXPECT_EQ(graph_cases[3].semiring, "plus-pair");
  EXPECT_EQ(graph_cases[3].mask, "none");
  for (const GraphCase& c : graph_cases) {
    EXPECT_NE(find_test_semiring(c.semiring), nullptr) << c.semiring;
  }
}

// --- R (15.3.1) ------------------------------------------------------------

TEST(SpgemmGroupMatrix, NoVertex) {
  const Pattern r = group_matrix(0);
  EXPECT_EQ(r.rows(), 0);
  EXPECT_EQ(r.cols(), 0);
  EXPECT_EQ(row_ptr_of(r), (std::vector<offset_t>{0}));
}

TEST(SpgemmGroupMatrix, SmallSizes) {
  EXPECT_EQ(row_ptr_of(group_matrix(1)), (std::vector<offset_t>{0, 1}));
  EXPECT_EQ(row_ptr_of(group_matrix(4)), (std::vector<offset_t>{0, 4}));
  EXPECT_EQ(row_ptr_of(group_matrix(5)), (std::vector<offset_t>{0, 4, 5}));
  EXPECT_EQ(group_matrix(5).cols(), 5);
  EXPECT_EQ(col_idx_of(group_matrix(5)), (std::vector<index_t>{0, 1, 2, 3, 4}));
}

TEST(SpgemmGroupMatrix, GoldenTen) {
  const Pattern r = group_matrix(10);
  EXPECT_EQ(r.rows(), 3);
  EXPECT_EQ(r.cols(), 10);
  EXPECT_EQ(row_ptr_of(r), (std::vector<offset_t>{0, 4, 8, 10}));
  EXPECT_EQ(col_idx_of(r), (std::vector<index_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
}

TEST(SpgemmGroupMatrix, NegativeSize) {
  EXPECT_THROW(static_cast<void>(group_matrix(-1)), std::invalid_argument);
}

// --- Masks of the small cases (15.6.1) -------------------------------------

TEST(SpgemmMask, StreamSeed) { EXPECT_EQ(derive_seed(1, "spgemm/mask"), 0xd08f37681b4646b5ULL); }

TEST(SpgemmMask, GoldenRandom) {
  const Pattern a(4, 6, {0, 0, 0, 0, 0}, {});
  const Pattern m = spgemm_mask("random", a.view(), 5, 1);
  EXPECT_EQ(m.rows(), 4);
  EXPECT_EQ(m.cols(), 5);
  EXPECT_EQ(row_ptr_of(m), (std::vector<offset_t>{0, 2, 5, 8, 10}));
  EXPECT_EQ(col_idx_of(m), (std::vector<index_t>{1, 4, 2, 3, 4, 1, 2, 4, 1, 4}));

  const Pattern small(3, 2, {0, 0, 0, 0}, {});
  const Pattern m3 = spgemm_mask("random", small.view(), 4, 1);
  EXPECT_EQ(row_ptr_of(m3), (std::vector<offset_t>{0, 1, 3, 5}));
  EXPECT_EQ(col_idx_of(m3), (std::vector<index_t>{1, 2, 3, 1, 2}));
}

TEST(SpgemmMask, RandomDependsOnTheSeed) {
  const Pattern a(4, 6, {0, 0, 0, 0, 0}, {});
  const Pattern m = spgemm_mask("random", a.view(), 5, 2);
  EXPECT_EQ(row_ptr_of(m), (std::vector<offset_t>{0, 2, 6, 7, 11}));
  EXPECT_EQ(col_idx_of(m), (std::vector<index_t>{0, 3, 1, 2, 3, 4, 0, 1, 2, 3, 4}));
}

TEST(SpgemmMask, RandomIsAboutHalf) {
  const Pattern a(200, 1, std::vector<offset_t>(201, 0), {});
  const Pattern m = spgemm_mask("random", a.view(), 200, 1);
  EXPECT_GT(m.entries(), 18000);
  EXPECT_LT(m.entries(), 22000);
}

TEST(SpgemmMask, ZerosAndOnes) {
  const Pattern a(3, 2, {0, 0, 0, 0}, {});
  const Pattern zeros = spgemm_mask("zeros", a.view(), 4, 1);
  EXPECT_EQ(zeros.rows(), 3);
  EXPECT_EQ(zeros.cols(), 4);
  EXPECT_EQ(zeros.entries(), 0);
  const Pattern ones = spgemm_mask("ones", a.view(), 4, 1);
  EXPECT_EQ(row_ptr_of(ones), (std::vector<offset_t>{0, 4, 8, 12}));
  EXPECT_EQ(col_idx_of(ones), (std::vector<index_t>{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}));
  // A grid without a row or a column has no position.
  const Pattern none_rows(0, 3, {0}, {});
  EXPECT_EQ(spgemm_mask("ones", none_rows.view(), 4, 1).entries(), 0);
  EXPECT_EQ(spgemm_mask("random", a.view(), 0, 1).entries(), 0);
}

TEST(SpgemmMask, PatternOfA) {
  const Pattern a(3, 3, {0, 2, 2, 3}, {0, 2, 1});
  const Pattern m = spgemm_mask("a", a.view(), 3, 1);
  EXPECT_EQ(row_ptr_of(m), row_ptr_of(a));
  EXPECT_EQ(col_idx_of(m), col_idx_of(a));
  EXPECT_THROW(static_cast<void>(spgemm_mask("a", a.view(), 4, 1)), std::invalid_argument);
}

TEST(SpgemmMask, RefusedKeysAndSizes) {
  const Pattern a(2, 2, {0, 0, 0}, {});
  EXPECT_THROW(static_cast<void>(spgemm_mask("none", a.view(), 2, 1)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(spgemm_mask("values", a.view(), 2, 1)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(spgemm_mask("ones", a.view(), -1, 1)), std::invalid_argument);
}

// --- Product counts (15.3.6) -----------------------------------------------

TEST(SpgemmProducts, UnmaskedHandCase) {
  // A: 2 x 3, rows {0, 2} and {1}; B: 3 rows of the lengths 2, 0, 3.
  const Pattern a(2, 3, {0, 2, 3}, {0, 2, 1});
  const std::vector<offset_t> b_row_ptr{0, 2, 2, 5};
  EXPECT_EQ(unmasked_products(a.view(), b_row_ptr), 2 + 3 + 0);
}

TEST(SpgemmProducts, UnmaskedOfRTimesAIsTheEntriesOfA) {
  const Pattern a = undirected(7, {{0, 1}, {0, 6}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {1, 5}});
  EXPECT_EQ(unmasked_products(group_matrix(7).view(), a.row_ptr()), a.entries());
}

TEST(SpgemmProducts, UnmaskedRefusesAWrongB) {
  const Pattern a(2, 3, {0, 2, 3}, {0, 2, 1});
  const std::vector<offset_t> b_row_ptr{0, 2, 2};
  EXPECT_THROW(static_cast<void>(unmasked_products(a.view(), b_row_ptr)), std::invalid_argument);
}

TEST(SpgemmProducts, SymmetricMaskedGolden) {
  EXPECT_EQ(symmetric_masked_products(undirected(3, {{0, 1}, {0, 2}, {1, 2}}).view()), 6);
  // tests/data/graphs/two_triangles.mtx
  EXPECT_EQ(symmetric_masked_products(
                undirected(6, {{0, 1}, {0, 2}, {1, 2}, {3, 4}, {3, 5}, {4, 5}}).view()),
            12);
  EXPECT_EQ(symmetric_masked_products(complete_graph(4).view()), 24);
  EXPECT_EQ(symmetric_masked_products(complete_graph(5).view()), 60);
  EXPECT_EQ(symmetric_masked_products(complete_graph(7).view()), 210);
  // Two triangles with the common edge 0-2, and the pendant edge 3-4.
  EXPECT_EQ(symmetric_masked_products(
                undirected(5, {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 2}, {3, 4}}).view()),
            12);
}

TEST(SpgemmProducts, SymmetricMaskedWithoutTriangles) {
  EXPECT_EQ(symmetric_masked_products(Pattern().view()), 0);
  EXPECT_EQ(symmetric_masked_products(undirected(4, {{0, 1}, {1, 2}, {2, 3}, {3, 0}}).view()), 0);
  EXPECT_EQ(symmetric_masked_products(undirected(3, {}).view()), 0);
}

TEST(SpgemmProducts, SymmetricMaskedRefusesANonSquareMatrix) {
  const Pattern a(2, 3, {0, 1, 1}, {2});
  EXPECT_THROW(static_cast<void>(symmetric_masked_products(a.view())), std::invalid_argument);
}

// A row_ptr that starts at 0 and ends with the entries but decreases: a walk
// over its rows would read outside col_idx, so each function refuses it, as
// the mask check does.
// CsrMatrix refuses such a row_ptr, so the test makes the view by hand.
TEST(SpgemmProducts, DecreasingRowPtrIsRefused) {
  const std::vector<offset_t> row_ptr{0, 2, 1, 2};
  const std::vector<index_t> col_idx{1, 2};
  const CsrView<pattern_t> a{3, 3, row_ptr, col_idx};
  const std::vector<offset_t> b_row_ptr{0, 1, 2, 3};
  EXPECT_THROW(static_cast<void>(spgemm_mask("a", a, 3, 1)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(unmasked_products(a, b_row_ptr)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(symmetric_masked_products(a)), std::invalid_argument);
}

// Random graphs (rules/layer-1/test-discipline.md, "Randomized Tests"): the
// count equals 6 times the triangles of a walk over all triples of vertices,
// and the products of R times A equal the entries of A.
TEST(SpgemmProducts, RandomGraphs) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    const auto n = static_cast<index_t>(rng.below(30));
    const std::uint64_t density = 1 + rng.below(8);  // an edge with probability density / 10
    std::vector<std::vector<bool>> adjacent(static_cast<std::size_t>(n),
                                            std::vector<bool>(static_cast<std::size_t>(n)));
    std::vector<std::pair<index_t, index_t>> edges;
    for (index_t u = 0; u < n; ++u) {
      for (index_t v = u + 1; v < n; ++v) {
        if (rng.below(10) < density) {
          edges.emplace_back(u, v);
          adjacent[static_cast<std::size_t>(u)][static_cast<std::size_t>(v)] = true;
          adjacent[static_cast<std::size_t>(v)][static_cast<std::size_t>(u)] = true;
        }
      }
    }
    offset_t triangles = 0;
    for (std::size_t u = 0; u < adjacent.size(); ++u) {
      for (std::size_t v = u + 1; v < adjacent.size(); ++v) {
        for (std::size_t w = v + 1; w < adjacent.size(); ++w) {
          triangles += adjacent[u][v] && adjacent[v][w] && adjacent[u][w] ? 1 : 0;
        }
      }
    }
    const Pattern a = undirected(n, edges);
    EXPECT_EQ(symmetric_masked_products(a.view()), 6 * triangles);
    EXPECT_EQ(unmasked_products(group_matrix(n).view(), a.row_ptr()), a.entries());
  }
}

}  // namespace
}  // namespace sagmal::spgemm
