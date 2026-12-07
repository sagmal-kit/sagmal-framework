// Tests of the basic types, of CsrView (docs/architecture.md, 10.2), and of
// CsrResult and pattern_view (15.2.2).

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

// Every core header. The program links only sagmal::core, so this file shows
// that the core builds without Kokkos (docs/architecture.md, section 3).
#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/csrbin.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/names.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/timing.hpp"
#include "sagmal/core/internal/weights.hpp"
#include "sagmal/core/run_context.hpp"
#include "sagmal/core/timer.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {
namespace {

TEST(Types, SizesAndSignedness) {
  static_assert(sizeof(index_t) == 4 && std::is_signed_v<index_t>);
  static_assert(sizeof(offset_t) == 8 && std::is_signed_v<offset_t>);
  static_assert(std::is_same_v<weight_t, double>);
  static_assert(sizeof(mask_t) == 1 && std::is_unsigned_v<mask_t>);
  static_assert(std::is_trivially_copyable_v<pattern_t>);
  static_assert(std::is_empty_v<pattern_t>);
  SUCCEED();
}

TEST(Types, CoreHeadersBuildWithoutKokkos) {
#ifdef KOKKOS_VERSION
  FAIL() << "a core header includes Kokkos";
#else
  SUCCEED();
#endif
}

TEST(CsrView, EntriesOfDefaultViewIsZero) {
  const CsrView<double> weighted;
  const CsrView<pattern_t> pattern;
  EXPECT_EQ(weighted.entries(), 0);
  EXPECT_EQ(pattern.entries(), 0);
  EXPECT_EQ(weighted.rows, 0);
  EXPECT_EQ(pattern.cols, 0);
}

TEST(CsrView, PatternValueIsPatternT) {
  const std::vector<offset_t> row_ptr{0, 1};
  const std::vector<index_t> col_idx{0};
  const CsrView<pattern_t> view{1, 1, row_ptr, col_idx};
  static_assert(std::is_same_v<decltype(view.value(0)), pattern_t>);
  EXPECT_EQ(view.entries(), 1);
}

TEST(CsrView, ValueReadsTheArray) {
  const std::vector<offset_t> row_ptr{0, 2, 3};
  const std::vector<index_t> col_idx{0, 1, 1};
  const std::vector<double> values{1.5, -2.0, 4.25};
  const CsrView<double> view{2, 2, row_ptr, col_idx, values};
  EXPECT_EQ(view.entries(), 3);
  EXPECT_EQ(view.value(0), 1.5);
  EXPECT_EQ(view.value(1), -2.0);
  EXPECT_EQ(view.value(2), 4.25);
  EXPECT_EQ(&view.value(2), &values[2]);
}

// pattern_view copies no data: the view of the pattern points to the arrays
// of the matrix (15.2.2).
TEST(PatternView, SharesTheArraysOfTheMatrix) {
  const std::vector<offset_t> row_ptr{0, 2, 3};
  const std::vector<index_t> col_idx{0, 2, 1};
  const std::vector<double> values{1.5, -2.0, 4.25};
  const CsrView<double> weighted{2, 3, row_ptr, col_idx, values};
  const CsrView<pattern_t> pattern = pattern_view(weighted);
  EXPECT_EQ(pattern.rows, 2);
  EXPECT_EQ(pattern.cols, 3);
  EXPECT_EQ(pattern.entries(), 3);
  EXPECT_EQ(pattern.row_ptr.data(), row_ptr.data());
  EXPECT_EQ(pattern.col_idx.data(), col_idx.data());
  EXPECT_EQ(pattern.row_ptr.size(), row_ptr.size());
  // The pattern of a pattern is the same view.
  const CsrView<pattern_t> again = pattern_view(pattern);
  EXPECT_EQ(again.col_idx.data(), col_idx.data());
  EXPECT_EQ(again.rows, 2);
}

// A kernel returns a CsrResult as an aggregate; a default one has an empty
// row_ptr (15.2.2).
TEST(CsrResult, IsAPlainAggregate) {
  static_assert(std::is_aggregate_v<CsrResult<double>>);
  static_assert(std::is_aggregate_v<CsrResult<std::int64_t>>);
  const CsrResult<double> none;
  EXPECT_EQ(none.rows, 0);
  EXPECT_EQ(none.cols, 0);
  EXPECT_TRUE(none.row_ptr.empty());
  std::vector<offset_t> rp{0, 1, 1};
  std::vector<index_t> ci{2};
  std::vector<std::int64_t> v{-7};
  const index_t* columns = ci.data();
  const CsrResult<std::int64_t> c{2, 3, std::move(rp), std::move(ci), std::move(v)};
  EXPECT_EQ(c.rows, 2);
  EXPECT_EQ(c.cols, 3);
  EXPECT_EQ(c.row_ptr, (std::vector<offset_t>{0, 1, 1}));
  EXPECT_EQ(c.col_idx.data(), columns);  // moved, not copied
  EXPECT_EQ(c.values, (std::vector<std::int64_t>{-7}));
}

}  // namespace
}  // namespace sagmal
