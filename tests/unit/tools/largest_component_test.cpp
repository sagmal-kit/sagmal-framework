// The largest connected component of the converter (docs/plan.md, step 8,
// DC8-5).

#include "largest_component.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <utility>
#include <vector>

#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::tools {
namespace {

// An undirected graph from its edges {u, v}, with an optional value for each
// edge.
NormalForm graph(index_t vertices, const std::vector<std::pair<index_t, index_t>>& edges,
                 const std::vector<weight_t>& values = {}) {
  EntryList list;
  list.vertices = vertices;
  for (std::size_t e = 0; e < edges.size(); ++e) {
    const auto [u, v] = edges[e];
    list.rows.insert(list.rows.end(), {u, v});
    list.cols.insert(list.cols.end(), {v, u});
    if (!values.empty()) {
      list.values.insert(list.values.end(), {values[e], values[e]});
    }
  }
  return normalize(std::move(list)).form;
}

std::vector<index_t> columns(const NormalForm& form) {
  const auto col_idx = form.structure.col_idx();
  return {col_idx.begin(), col_idx.end()};
}

std::vector<offset_t> row_ptr(const NormalForm& form) {
  const auto ptr = form.structure.row_ptr();
  return {ptr.begin(), ptr.end()};
}

TEST(KeepLargestComponent, ConnectedGraphDoesNotChange) {
  const NormalForm input = graph(4, {{0, 1}, {1, 2}, {2, 3}});
  const ComponentResult result = keep_largest_component(input);
  EXPECT_EQ(result.components, 1);
  EXPECT_EQ(result.removed_vertices, 0);
  EXPECT_EQ(result.removed_entries, 0);
  EXPECT_EQ(graph_hash(result.form.structure, result.form.values),
            graph_hash(input.structure, input.values));
}

TEST(KeepLargestComponent, LaterLargerComponentWinsAndKeepsTheOrder) {
  // Components {0, 3} and {1, 2, 4}. The new numbers: 1 -> 0, 2 -> 1, 4 -> 2.
  const ComponentResult result = keep_largest_component(graph(5, {{0, 3}, {1, 2}, {2, 4}}));
  EXPECT_EQ(result.components, 2);
  EXPECT_EQ(result.form.structure.rows(), 3);
  EXPECT_EQ(result.removed_vertices, 2);
  EXPECT_EQ(result.removed_entries, 2);
  EXPECT_EQ(row_ptr(result.form), (std::vector<offset_t>{0, 1, 3, 4}));
  EXPECT_EQ(columns(result.form), (std::vector<index_t>{1, 0, 2, 1}));
}

TEST(KeepLargestComponent, TieKeepsTheComponentWithTheSmallestVertex) {
  // Components {1, 3} and {0, 2}, both with two vertices.
  const ComponentResult result = keep_largest_component(graph(4, {{1, 3}, {0, 2}}));
  EXPECT_EQ(result.components, 2);
  EXPECT_EQ(result.form.structure.rows(), 2);
  EXPECT_EQ(columns(result.form), (std::vector<index_t>{1, 0}));
}

TEST(KeepLargestComponent, IsolatedVerticesAreComponents) {
  const ComponentResult result = keep_largest_component(graph(5, {{1, 3}}));
  EXPECT_EQ(result.components, 4);
  EXPECT_EQ(result.form.structure.rows(), 2);
  EXPECT_EQ(result.removed_vertices, 3);
  EXPECT_EQ(result.removed_entries, 0);
}

TEST(KeepLargestComponent, ValuesMoveWithTheirEntries) {
  // Components {0, 1} and {2, 3, 4}; the edge {2, 3} has 7, the edge {3, 4} has 9.
  const ComponentResult result =
      keep_largest_component(graph(5, {{0, 1}, {2, 3}, {3, 4}}, {5.0, 7.0, 9.0}));
  EXPECT_EQ(result.form.values, (std::vector<weight_t>{7.0, 7.0, 9.0, 9.0}));
  EXPECT_EQ(columns(result.form), (std::vector<index_t>{1, 0, 2, 1}));
}

TEST(KeepLargestComponent, GraphWithoutVertices) {
  const ComponentResult result = keep_largest_component(NormalForm{});
  EXPECT_EQ(result.components, 0);
  EXPECT_EQ(result.form.structure.rows(), 0);
}

TEST(KeepLargestComponent, DirectedGraphIsRefused) {
  EntryList list;
  list.vertices = 2;
  list.rows = {0};
  list.cols = {1};
  const NormalForm directed = normalize(std::move(list)).form;
  EXPECT_THROW(static_cast<void>(keep_largest_component(directed)), std::invalid_argument);
}

}  // namespace
}  // namespace sagmal::tools
