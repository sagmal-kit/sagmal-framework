// Tests of CsrMatrix and find_csr_defect (ADR-002, point 6).

#include "sagmal/core/internal/csr_matrix.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "sagmal/core/types.hpp"

namespace sagmal {
namespace {

struct ValidCase {
  std::string name;
  index_t rows;
  index_t cols;
  std::vector<offset_t> row_ptr;
  std::vector<index_t> col_idx;
};

class CsrMatrixValid : public ::testing::TestWithParam<ValidCase> {};

TEST_P(CsrMatrixValid, AcceptsValid) {
  const ValidCase& c = GetParam();
  EXPECT_FALSE(find_csr_defect(c.rows, c.cols, c.row_ptr, c.col_idx, 0).has_value());
  const CsrMatrix<pattern_t> pattern(c.rows, c.cols, c.row_ptr, c.col_idx);
  EXPECT_EQ(pattern.rows(), c.rows);
  EXPECT_EQ(pattern.cols(), c.cols);
  EXPECT_EQ(pattern.entries(), static_cast<offset_t>(c.col_idx.size()));
  const std::vector<double> values(c.col_idx.size(), 2.5);
  const CsrMatrix<double> weighted(c.rows, c.cols, c.row_ptr, c.col_idx, values);
  EXPECT_EQ(weighted.values().size(), c.col_idx.size());
  EXPECT_EQ(weighted.view().entries(), weighted.entries());
}

INSTANTIATE_TEST_SUITE_P(
    CsrMatrix, CsrMatrixValid,
    ::testing::Values(ValidCase{"zero_by_zero", 0, 0, {0}, {}},
                      ValidCase{"three_by_zero", 3, 0, {0, 0, 0, 0}, {}},
                      ValidCase{"rows_without_entries", 4, 4, {0, 0, 2, 2, 3}, {0, 3, 1}},
                      ValidCase{"one_entry", 1, 1, {0, 1}, {0}},
                      ValidCase{"non_square", 2, 5, {0, 2, 3}, {1, 4, 0}}),
    [](const auto& test_case) { return test_case.param.name; });

TEST(CsrMatrix, DefaultIsZeroByZero) {
  const CsrMatrix<pattern_t> pattern;
  EXPECT_EQ(pattern.rows(), 0);
  EXPECT_EQ(pattern.cols(), 0);
  EXPECT_EQ(pattern.row_ptr().size(), 1U);
  EXPECT_EQ(pattern.row_ptr()[0], 0);
  const CsrMatrix<double> weighted;
  EXPECT_TRUE(weighted.values().empty());
}

TEST(CsrMatrix, ViewSharesMemory) {
  const CsrMatrix<double> m(2, 2, {0, 1, 2}, {1, 0}, {3.0, 4.0});
  const CsrView<double> view = m.view();
  EXPECT_EQ(view.rows, 2);
  EXPECT_EQ(view.cols, 2);
  EXPECT_EQ(view.row_ptr.data(), m.row_ptr().data());
  EXPECT_EQ(view.col_idx.data(), m.col_idx().data());
  EXPECT_EQ(view.values.data(), m.values().data());
  const CsrMatrix<pattern_t> p(2, 2, {0, 1, 2}, {1, 0});
  EXPECT_EQ(p.view().col_idx.data(), p.col_idx().data());
}

struct BrokenCase {
  std::string name;
  std::int64_t rows;
  std::int64_t cols;
  std::vector<offset_t> row_ptr;
  std::vector<index_t> col_idx;
  std::int64_t values_size;
  std::string message;
  CsrArray array;
  std::int64_t position;
};

class CsrMatrixBroken : public ::testing::TestWithParam<BrokenCase> {};

TEST_P(CsrMatrixBroken, RejectsBrokenStructure) {
  const BrokenCase& c = GetParam();
  const std::optional<CsrDefect> defect =
      find_csr_defect(c.rows, c.cols, c.row_ptr, c.col_idx, c.values_size);
  if (!defect.has_value()) {
    FAIL() << "no defect found";
  }
  EXPECT_EQ(defect->message, c.message);
  EXPECT_EQ(defect->array, c.array);
  EXPECT_EQ(defect->position, c.position);
  if (c.rows >= 0 && c.cols >= 0 && c.values_size == 0) {
    try {
      const CsrMatrix<pattern_t> m(static_cast<index_t>(c.rows), static_cast<index_t>(c.cols),
                                   c.row_ptr, c.col_idx);
      FAIL() << "the constructor accepted a broken matrix";
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(std::string(error.what()), c.message);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    CsrMatrix, CsrMatrixBroken,
    ::testing::Values(
        BrokenCase{
            "negative_rows", -1, 2, {0}, {}, 0, "rows -1 is negative", CsrArray::dimensions, 0},
        BrokenCase{
            "negative_cols", 1, -2, {0, 0}, {}, 0, "cols -2 is negative", CsrArray::dimensions, 0},
        BrokenCase{"row_ptr_size",
                   2,
                   2,
                   {0, 1},
                   {0},
                   0,
                   "row_ptr has 2 elements; rows + 1 = 3 are needed",
                   CsrArray::row_ptr,
                   2},
        BrokenCase{"row_ptr_too_long",
                   1,
                   2,
                   {0, 1, 1},
                   {0},
                   0,
                   "row_ptr has 3 elements; rows + 1 = 2 are needed",
                   CsrArray::row_ptr,
                   2},
        BrokenCase{"first_not_zero",
                   2,
                   2,
                   {1, 1, 2},
                   {0, 1},
                   0,
                   "row_ptr[0] is 1, not 0",
                   CsrArray::row_ptr,
                   0},
        BrokenCase{"decrease",
                   3,
                   3,
                   {0, 2, 1, 2},
                   {0, 1},
                   0,
                   "row_ptr decreases at index 2: 1 after 2",
                   CsrArray::row_ptr,
                   2},
        BrokenCase{"last_not_entries",
                   2,
                   2,
                   {0, 1, 1},
                   {0, 1},
                   0,
                   "row_ptr[2] is 1, but col_idx has 2 entries",
                   CsrArray::row_ptr,
                   2},
        BrokenCase{"column_negative",
                   2,
                   2,
                   {0, 1, 2},
                   {0, -1},
                   0,
                   "row 1: column -1 is not in [0, 2)",
                   CsrArray::col_idx,
                   1},
        BrokenCase{"column_equals_cols",
                   2,
                   2,
                   {0, 2, 2},
                   {0, 2},
                   0,
                   "row 0: column 2 is not in [0, 2)",
                   CsrArray::col_idx,
                   1},
        BrokenCase{"unsorted",
                   2,
                   3,
                   {0, 1, 3},
                   {0, 2, 1},
                   0,
                   "row 1: column 1 is not larger than column 2 before it",
                   CsrArray::col_idx,
                   2},
        BrokenCase{"duplicate",
                   1,
                   3,
                   {0, 2},
                   {1, 1},
                   0,
                   "row 0: column 1 is not larger than column 1 before it",
                   CsrArray::col_idx,
                   1},
        BrokenCase{"value_count",
                   2,
                   2,
                   {0, 1, 2},
                   {0, 1},
                   3,
                   "values has 3 elements; 0 or 2 are needed",
                   CsrArray::values,
                   2}),
    [](const auto& test_case) { return test_case.param.name; });

TEST(CsrMatrix, ValueConstructorNeedsOneValueForEachEntry) {
  EXPECT_THROW(CsrMatrix<double>(2, 2, {0, 1, 2}, {0, 1}, {1.0}), std::invalid_argument);
  EXPECT_THROW(CsrMatrix<double>(2, 2, {0, 1, 2}, {0, 1}, {}), std::invalid_argument);
  EXPECT_NO_THROW(CsrMatrix<double>(2, 2, {0, 0, 0}, {}, {}));
}

}  // namespace
}  // namespace sagmal
