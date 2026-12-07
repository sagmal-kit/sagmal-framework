// Tests of Graph (ADR-002, point 6).

#include "sagmal/core/internal/graph.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {
namespace {

// The edge {0, 1} in both directions and the arc (1, 2).
CsrMatrix<pattern_t> small_directed() { return {3, 3, {0, 1, 3, 3}, {1, 0, 2}}; }

CsrMatrix<pattern_t> triangle() { return {3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1}}; }

struct RejectCase {
  std::string name;
  CsrMatrix<pattern_t> structure;
  std::vector<weight_t> weights;
  std::string message;
};

class GraphRejects : public ::testing::TestWithParam<RejectCase> {};

TEST_P(GraphRejects, Rejects) {
  const RejectCase& c = GetParam();
  try {
    const Graph graph(c.structure, c.weights);
    FAIL() << "the graph was accepted";
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()), c.message);
  }
}

constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
constexpr double infinity = std::numeric_limits<double>::infinity();

INSTANTIATE_TEST_SUITE_P(
    Graph, GraphRejects,
    ::testing::Values(
        RejectCase{"not_square",
                   CsrMatrix<pattern_t>(2, 3, {0, 1, 1}, {2}),
                   {},
                   "a graph must be square: 2 rows, 3 columns"},
        RejectCase{"self_loop",
                   CsrMatrix<pattern_t>(2, 2, {0, 1, 2}, {1, 1}),
                   {},
                   "row 1 has the self-loop (1, 1)"},
        RejectCase{"nan_weight",
                   triangle(),
                   {1, 1, not_a_number, 1, 1, 1},
                   "weight 2 is not a finite number"},
        RejectCase{"infinite_weight",
                   triangle(),
                   {1, 1, 1, infinity, 1, 1},
                   "weight 3 is not a finite number"},
        RejectCase{
            "zero_weight", triangle(), {1, 0, 1, 1, 1, 1}, "weight 0 is not larger than zero"},
        RejectCase{"negative_weight",
                   triangle(),
                   {1, 1, 1, 1, 1, -1},
                   "weight -1 is not larger than zero"},
        RejectCase{"weight_count",
                   triangle(),
                   {1, 1},
                   "a graph with weights needs one weight for each entry: 6 entries, 2 weights"}),
    [](const auto& test_case) { return test_case.param.name; });

TEST(Graph, SymmetricFlag) {
  EXPECT_TRUE(Graph(triangle(), {}).symmetric());
  EXPECT_FALSE(Graph(small_directed(), {}).symmetric());
  EXPECT_TRUE(Graph(triangle(), {1, 2, 1, 3, 2, 3}).symmetric());
  EXPECT_FALSE(Graph(triangle(), {1, 2, 1, 3, 2, 4}).symmetric());
}

TEST(Graph, KnownSymmetryIsKept) {
  EXPECT_TRUE(Graph(triangle(), {}, KnownSymmetry{true}).symmetric());
  EXPECT_FALSE(Graph(small_directed(), {}, KnownSymmetry{false}).symmetric());
  EXPECT_THROW(static_cast<void>(Graph(triangle(), {1, 0, 1, 1, 1, 1}, KnownSymmetry{true})),
               std::invalid_argument);
}

#ifndef NDEBUG
TEST(Graph, WrongKnownSymmetryThrowsInDebugBuild) {
  EXPECT_THROW(static_cast<void>(Graph(small_directed(), {}, KnownSymmetry{true})),
               std::logic_error);
  EXPECT_THROW(static_cast<void>(Graph(triangle(), {}, KnownSymmetry{false})), std::logic_error);
}
#endif

TEST(Graph, ZeroVerticesIsValid) {
  const Graph empty;
  EXPECT_EQ(empty.vertices(), 0);
  EXPECT_EQ(empty.entries(), 0);
  EXPECT_TRUE(empty.symmetric());
  EXPECT_FALSE(empty.has_weights());
  EXPECT_EQ(empty.pattern().row_ptr.size(), 1U);
  const Graph also_empty(CsrMatrix<pattern_t>(), {});
  EXPECT_EQ(also_empty.vertices(), 0);
}

TEST(Graph, WeightedThrowsWithoutWeights) {
  const Graph graph(triangle(), {});
  EXPECT_FALSE(graph.has_weights());
  EXPECT_THROW(static_cast<void>(graph.weighted()), std::logic_error);
}

TEST(Graph, ViewsShareArrays) {
  const Graph graph(triangle(), {1, 2, 1, 3, 2, 3});
  EXPECT_TRUE(graph.has_weights());
  EXPECT_EQ(graph.vertices(), 3);
  EXPECT_EQ(graph.entries(), 6);
  const CsrView<pattern_t> pattern = graph.pattern();
  const CsrView<weight_t> weighted = graph.weighted();
  EXPECT_EQ(pattern.col_idx.data(), graph.structure().col_idx().data());
  EXPECT_EQ(weighted.col_idx.data(), graph.structure().col_idx().data());
  EXPECT_EQ(weighted.row_ptr.data(), graph.structure().row_ptr().data());
  EXPECT_EQ(weighted.values.data(), graph.weights().data());
  EXPECT_EQ(weighted.rows, 3);
  EXPECT_EQ(weighted.value(3), 3.0);
}

}  // namespace
}  // namespace sagmal
