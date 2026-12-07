// Tests of normalize, make_undirected and is_symmetric (ADR-002, point 6).

#include "sagmal/core/internal/normal_form.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/types.hpp"
#include "support/csr_compare.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

using testing::same_form;
using Model = std::map<std::pair<index_t, index_t>, weight_t>;

EntryList entries(index_t vertices, std::vector<index_t> rows, std::vector<index_t> cols,
                  std::vector<weight_t> values = {}, bool lower_triangle = false) {
  EntryList list;
  list.vertices = vertices;
  list.lower_triangle = lower_triangle;
  list.rows = std::move(rows);
  list.cols = std::move(cols);
  list.values = std::move(values);
  return list;
}

// The entries of a normal form as a map (i, j) -> value (0 for a pattern).
Model model_of(const NormalForm& form) {
  Model model;
  const auto row_ptr = form.structure.row_ptr();
  const auto col_idx = form.structure.col_idx();
  for (std::size_t i = 0; i + 1 < row_ptr.size(); ++i) {
    for (auto k = static_cast<std::size_t>(row_ptr[i]);
         k < static_cast<std::size_t>(row_ptr[i + 1]); ++k) {
      model[{static_cast<index_t>(i), col_idx[k]}] = form.values.empty() ? 0.0 : form.values[k];
    }
  }
  return model;
}

// The entries of a normal form as an entry list.
EntryList list_of(const NormalForm& form) {
  EntryList list;
  list.vertices = form.structure.rows();
  for (const auto& [key, value] : model_of(form)) {
    list.rows.push_back(key.first);
    list.cols.push_back(key.second);
    if (!form.values.empty()) {
      list.values.push_back(value);
    }
  }
  return list;
}

// A random list with self-loops and duplicates: n <= 64, at most 512 entries.
EntryList random_list(Rng& rng, bool with_values, bool lower_triangle) {
  const auto n = static_cast<index_t>(1 + rng.below(64));
  const std::uint64_t count = rng.below(513);
  EntryList list;
  list.vertices = n;
  list.lower_triangle = lower_triangle;
  for (std::uint64_t k = 0; k < count; ++k) {
    auto i = static_cast<index_t>(rng.below(static_cast<std::uint64_t>(n)));
    auto j = rng.below(8) == 0 ? i : static_cast<index_t>(rng.below(static_cast<std::uint64_t>(n)));
    if (lower_triangle && i < j) {
      std::swap(i, j);
    }
    list.rows.push_back(i);
    list.cols.push_back(j);
    if (with_values) {
      list.values.push_back(static_cast<weight_t>(rng.below(21)) - 10.0);
    }
  }
  // Some duplicates on purpose.
  for (std::uint64_t k = 0; k < count / 4; ++k) {
    const auto source = static_cast<std::size_t>(rng.below(count));
    list.rows.push_back(list.rows[source]);
    list.cols.push_back(list.cols[source]);
    if (with_values) {
      list.values.push_back(static_cast<weight_t>(rng.below(21)) - 10.0);
    }
  }
  return list;
}

// The expected result of normalize as a map, with the largest value.
Model expected_model(const EntryList& list) {
  Model model;
  const auto put = [&](index_t i, index_t j, weight_t v) {
    const auto [it, inserted] = model.emplace(std::make_pair(i, j), v);
    if (!inserted) {
      it->second = std::max(it->second, v);
    }
  };
  for (std::size_t k = 0; k < list.rows.size(); ++k) {
    const index_t i = list.rows[k];
    const index_t j = list.cols[k];
    if (i == j) {
      continue;
    }
    const weight_t v = list.values.empty() ? 0.0 : list.values[k];
    put(i, j, v);
    if (list.lower_triangle) {
      put(j, i, v);
    }
  }
  return model;
}

TEST(Normalize, RemovesAndCountsSelfLoops) {
  const NormalizeResult result = normalize(entries(3, {0, 0, 2, 1}, {0, 1, 2, 1}));
  EXPECT_EQ(result.corrections.self_loops, 3);
  EXPECT_EQ(result.corrections.merged, 0);
  EXPECT_TRUE(testing::same_array<offset_t>(result.form.structure.row_ptr(),
                                            std::vector<offset_t>{0, 1, 1, 1}));
  EXPECT_TRUE(
      testing::same_array<index_t>(result.form.structure.col_idx(), std::vector<index_t>{1}));
}

TEST(Normalize, MergesWithMaximum) {
  const NormalizeResult result = normalize(entries(2, {0, 0, 0}, {1, 1, 1}, {1, 3, 2}));
  EXPECT_EQ(result.corrections.merged, 2);
  EXPECT_EQ(result.form.structure.entries(), 1);
  EXPECT_EQ(result.form.values, std::vector<weight_t>{3});
  const NormalizeResult negative = normalize(entries(2, {0, 0}, {1, 1}, {-5, -2}));
  EXPECT_EQ(negative.form.values, std::vector<weight_t>{-2});
}

TEST(Normalize, LowerTriangleMirrorsWithoutCount) {
  const NormalizeResult result = normalize(entries(3, {1, 2, 1}, {0, 1, 1}, {5, 7, 9}, true));
  EXPECT_EQ(result.corrections, (Corrections{1, 0, 0, 0}));
  const Model expected{{{0, 1}, 5}, {{1, 0}, 5}, {{1, 2}, 7}, {{2, 1}, 7}};
  EXPECT_EQ(model_of(result.form), expected);
}

TEST(Normalize, DuplicateInLowerTriangleCountsTwoArcs) {
  const NormalizeResult result = normalize(entries(2, {1, 1}, {0, 0}, {1, 2}, true));
  EXPECT_EQ(result.corrections.merged, 2);
  const Model expected{{{0, 1}, 2}, {{1, 0}, 2}};
  EXPECT_EQ(model_of(result.form), expected);
}

TEST(Normalize, EmptyListAndVerticesWithoutEntries) {
  const NormalizeResult none = normalize(entries(0, {}, {}));
  EXPECT_EQ(none.form.structure.rows(), 0);
  EXPECT_EQ(none.form.structure.row_ptr().size(), 1U);
  const NormalizeResult isolated = normalize(entries(3, {}, {}));
  EXPECT_EQ(isolated.form.structure.rows(), 3);
  EXPECT_EQ(isolated.form.structure.entries(), 0);
  EXPECT_TRUE(isolated.form.values.empty());
  EXPECT_EQ(isolated.corrections, Corrections{});
}

struct PreconditionCase {
  std::string name;
  EntryList list;
};

class NormalizeRejects : public ::testing::TestWithParam<PreconditionCase> {};

TEST_P(NormalizeRejects, RejectsPreconditions) {
  EXPECT_THROW(static_cast<void>(normalize(GetParam().list)), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(
    Normalize, NormalizeRejects,
    ::testing::Values(
        PreconditionCase{"negative_vertices", entries(-1, {}, {})},
        PreconditionCase{"row_out_of_range", entries(2, {2}, {0})},
        PreconditionCase{"column_negative", entries(2, {0}, {-1})},
        PreconditionCase{"size_mismatch", entries(2, {0, 1}, {1})},
        PreconditionCase{"value_count", entries(2, {0, 1}, {1, 0}, {1.0})},
        PreconditionCase{"nan_value",
                         entries(2, {0}, {1}, {std::numeric_limits<double>::quiet_NaN()})},
        PreconditionCase{"infinite_value",
                         entries(2, {0}, {1}, {std::numeric_limits<double>::infinity()})},
        PreconditionCase{"above_diagonal", entries(2, {0}, {1}, {}, true)}),
    [](const auto& test_case) { return test_case.param.name; });

TEST(MakeUndirected, AddsReverseArcs) {
  const NormalForm form{CsrMatrix<pattern_t>(3, 3, {0, 1, 3, 3}, {1, 0, 2}), {}};
  const NormalizeResult result = make_undirected(form);
  EXPECT_EQ(result.corrections, (Corrections{0, 0, 1, 0}));
  const Model expected{{{0, 1}, 0}, {{1, 0}, 0}, {{1, 2}, 0}, {{2, 1}, 0}};
  EXPECT_EQ(model_of(result.form), expected);
  EXPECT_TRUE(is_symmetric(result.form.structure, result.form.values));
}

TEST(MakeUndirected, UnequalPairsGetMaximumCountedOnce) {
  const NormalForm form{CsrMatrix<pattern_t>(3, 3, {0, 1, 3, 3}, {1, 0, 2}), {2, 5, 3}};
  const NormalizeResult result = make_undirected(form);
  EXPECT_EQ(result.corrections, (Corrections{0, 0, 1, 1}));
  const Model expected{{{0, 1}, 5}, {{1, 0}, 5}, {{1, 2}, 3}, {{2, 1}, 3}};
  EXPECT_EQ(model_of(result.form), expected);
}

TEST(MakeUndirected, SymmetricInputUnchanged) {
  const NormalForm form{CsrMatrix<pattern_t>(3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1}),
                        {1, 2, 1, 3, 2, 3}};
  const NormalizeResult result = make_undirected(form);
  EXPECT_EQ(result.corrections, Corrections{});
  EXPECT_TRUE(same_form(result.form, form));
}

TEST(IsSymmetric, PatternAndValues) {
  const CsrMatrix<pattern_t> triangle(3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1});
  EXPECT_TRUE(is_symmetric(triangle, {}));
  const std::vector<weight_t> equal{1, 2, 1, 3, 2, 3};
  EXPECT_TRUE(is_symmetric(triangle, equal));
  const std::vector<weight_t> unequal{1, 2, 1, 3, 2, 4};
  EXPECT_FALSE(is_symmetric(triangle, unequal));
  const CsrMatrix<pattern_t> one_arc(2, 2, {0, 1, 1}, {1});
  EXPECT_FALSE(is_symmetric(one_arc, {}));
  const CsrMatrix<pattern_t> not_square(2, 3, {0, 1, 1}, {2});
  EXPECT_FALSE(is_symmetric(not_square, {}));
  EXPECT_TRUE(is_symmetric(CsrMatrix<pattern_t>(), {}));
  const std::vector<weight_t> wrong_count{1};
  EXPECT_THROW(static_cast<void>(is_symmetric(triangle, wrong_count)), std::invalid_argument);
}

// Each randomized test runs over all fixed seeds, with and without values,
// for a general list and for a lower triangle.
template <class Check>
void for_each_random_list(Check check) {
  for (const std::uint64_t seed : testing::test_seeds) {
    for (const bool with_values : {false, true}) {
      for (const bool lower : {false, true}) {
        SCOPED_TRACE("seed=" + std::to_string(seed) + " values=" + std::to_string(with_values) +
                     " lower=" + std::to_string(lower));
        Rng rng(seed);
        check(random_list(rng, with_values, lower), rng);
      }
    }
  }
}

TEST(Normalize, PropertyResultIsNormal) {
  for_each_random_list([](const EntryList& list, Rng& /*rng*/) {
    const NormalizeResult result = normalize(list);
    const auto& s = result.form.structure;
    EXPECT_EQ(s.rows(), list.vertices);
    EXPECT_EQ(s.cols(), list.vertices);
    EXPECT_FALSE(find_csr_defect(s.rows(), s.cols(), s.row_ptr(), s.col_idx(),
                                 static_cast<std::int64_t>(result.form.values.size()))
                     .has_value());
    for (const auto& [key, value] : model_of(result.form)) {
      EXPECT_NE(key.first, key.second);
    }
    EXPECT_EQ(result.form.values.empty(), list.values.empty());
    if (list.lower_triangle) {
      EXPECT_TRUE(is_symmetric(s, result.form.values));
    }
  });
}

TEST(Normalize, PropertyPairSetAndMaxMatchModel) {
  for_each_random_list([](const EntryList& list, Rng& /*rng*/) {
    const NormalizeResult result = normalize(list);
    EXPECT_EQ(model_of(result.form), expected_model(list));
  });
}

TEST(Normalize, PropertyInputOrderInvariant) {
  for_each_random_list([](const EntryList& list, Rng& rng) {
    const auto count = static_cast<index_t>(list.rows.size());
    const std::vector<index_t> order = random_permutation(count, rng);
    EntryList shuffled = list;
    for (std::size_t k = 0; k < order.size(); ++k) {
      const auto source = static_cast<std::size_t>(order[k]);
      shuffled.rows[k] = list.rows[source];
      shuffled.cols[k] = list.cols[source];
      if (!list.values.empty()) {
        shuffled.values[k] = list.values[source];
      }
    }
    const NormalizeResult a = normalize(list);
    const NormalizeResult b = normalize(shuffled);
    EXPECT_TRUE(same_form(a.form, b.form));
    EXPECT_EQ(a.corrections, b.corrections);
    EXPECT_EQ(graph_hash(a.form.structure, a.form.values),
              graph_hash(b.form.structure, b.form.values));
  });
}

TEST(Normalize, PropertyIdempotent) {
  for_each_random_list([](const EntryList& list, Rng& /*rng*/) {
    const NormalizeResult first = normalize(list);
    const NormalizeResult second = normalize(list_of(first.form));
    EXPECT_EQ(second.corrections, Corrections{});
    EXPECT_TRUE(same_form(first.form, second.form));
  });
}

TEST(Normalize, PropertyEntryCountBalance) {
  for_each_random_list([](const EntryList& list, Rng& /*rng*/) {
    if (list.lower_triangle) {
      return;  // the mirror adds entries without a count
    }
    const NormalizeResult result = normalize(list);
    EXPECT_EQ(static_cast<offset_t>(list.rows.size()), result.form.structure.entries() +
                                                           result.corrections.self_loops +
                                                           result.corrections.merged);
  });
}

// True if each entry (i, j) of the model has (j, i) with an equal value.
bool model_is_symmetric(const Model& model) {
  return std::all_of(model.begin(), model.end(), [&model](const auto& entry) {
    const auto mirror = model.find({entry.first.second, entry.first.first});
    return mirror != model.end() && mirror->second == entry.second;
  });
}

// is_symmetric agrees with the model on random forms, on symmetric forms and
// on symmetric forms with one change (one value changed or one entry removed).
TEST(IsSymmetric, PropertyMatchesModel) {
  for_each_random_list([](const EntryList& list, Rng& rng) {
    const NormalForm form = normalize(list).form;
    EXPECT_EQ(is_symmetric(form.structure, form.values), model_is_symmetric(model_of(form)));
    const NormalForm symmetric = make_undirected(form).form;
    EXPECT_TRUE(is_symmetric(symmetric.structure, symmetric.values));
    const auto entries = static_cast<std::uint64_t>(symmetric.structure.entries());
    if (entries == 0) {
      return;
    }
    const auto k = static_cast<std::size_t>(rng.below(entries));
    if (!symmetric.values.empty()) {
      NormalForm changed = symmetric;
      changed.values[k] += 0.5;
      EXPECT_FALSE(is_symmetric(changed.structure, changed.values));
    }
    EntryList fewer = list_of(symmetric);
    fewer.rows.erase(fewer.rows.begin() + static_cast<std::ptrdiff_t>(k));
    fewer.cols.erase(fewer.cols.begin() + static_cast<std::ptrdiff_t>(k));
    if (!fewer.values.empty()) {
      fewer.values.erase(fewer.values.begin() + static_cast<std::ptrdiff_t>(k));
    }
    const NormalForm removed = normalize(fewer).form;
    EXPECT_FALSE(is_symmetric(removed.structure, removed.values));
  });
}

TEST(MakeUndirected, PropertyIsUnionWithReverse) {
  for_each_random_list([](const EntryList& list, Rng& /*rng*/) {
    const NormalForm form = normalize(list).form;
    const Model input = model_of(form);
    Model expected = input;
    for (const auto& [key, value] : input) {
      const auto [it, inserted] = expected.emplace(std::make_pair(key.second, key.first), value);
      if (!inserted) {
        it->second = std::max(it->second, value);
      }
    }
    offset_t added = 0;
    offset_t unequal = 0;
    for (const auto& [key, value] : input) {
      const auto reverse = input.find({key.second, key.first});
      if (reverse == input.end()) {
        ++added;
      } else if (reverse->second != value && key.first < key.second) {
        ++unequal;
      }
    }
    const NormalizeResult result = make_undirected(form);
    EXPECT_EQ(model_of(result.form), expected);
    EXPECT_EQ(result.corrections, (Corrections{0, 0, added, unequal}));
    EXPECT_TRUE(is_symmetric(result.form.structure, result.form.values));
    EXPECT_EQ(result.form.values.empty(), form.values.empty());
  });
}

TEST(WeightError, NamesTheValueAndTheRange) {
  EXPECT_EQ(weight_error(1.0), "");
  EXPECT_EQ(weight_error(1024.0), "");
  EXPECT_EQ(weight_error(2.5), "weight 2.5 is not an integer from 1 to 1024");
  EXPECT_EQ(weight_error(1025.0), "weight 1025 is not an integer from 1 to 1024");
  EXPECT_EQ(weight_error(0.0), "weight 0 is not an integer from 1 to 1024");
  EXPECT_EQ(weight_error(-1.0), "weight -1 is not an integer from 1 to 1024");
  EXPECT_EQ(weight_error(1e-300), "weight 1e-300 is not an integer from 1 to 1024");
  EXPECT_EQ(weight_error(std::numeric_limits<double>::quiet_NaN()),
            "weight nan is not an integer from 1 to 1024");
}

}  // namespace
}  // namespace sagmal
