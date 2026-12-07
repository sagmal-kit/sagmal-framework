// The public small K2 cases in tests/data/cases/spgemm (docs/architecture.md,
// 15.6): the folder loads with the reader of the runner, the index holds the
// 63 cases of 15.6.1, each mask file follows its rule, the products field is
// the sum of the plus-pair result, the items of 11.4 exist, and each file of
// the folder belongs to the index. The test reads the expected files and
// calculates no K2 result (ADR-008, point 1).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/kernels/internal/spgemm_inputs.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"
#include "sagmal/kernels/internal/spgemm_small_cases.hpp"
#include "support/test_data.hpp"

namespace sagmal::spgemm {
namespace {

std::filesystem::path cases_folder() {
  return sagmal::testing::test_data_dir() / "cases" / std::string(small_case_folder);
}

// The inputs of 15.6.1 with their sizes and masks.
struct Input {
  std::string_view name;
  index_t a_rows, inner, b_cols;
  std::vector<std::string_view> masks;
};

const std::vector<Input>& inputs() {
  static const std::vector<Input> table{
      {"rect", 4, 6, 5, {"none", "random", "zeros", "ones"}},
      {"square", 6, 6, 6, {"none", "random", "a"}},
      {"empty-rows", 6, 4, 6, {"none", "random"}},
      {"one-entry", 5, 5, 5, {"none", "random"}},
      {"no-rows", 0, 3, 4, {"none", "random"}},
      {"no-inner", 3, 0, 4, {"none", "ones"}},
      {"no-columns", 3, 4, 0, {"none", "random"}},
      {"long-row", 3, 1500, 4, {"none", "random"}},
      {"hub", 40, 3, 40, {"none", "random"}},
  };
  return table;
}

// The index and the data of each case, read once for the program.
struct Loaded {
  SmallCaseIndex index;
  std::map<std::string, SmallCaseData, std::less<>> data;  // by key
};

const Loaded& loaded() {
  static const Loaded all = [] {
    const FileSystemOpener files;
    Loaded l;
    l.index = read_small_case_index(files, cases_folder());
    for (const SmallCaseLine& line : l.index.cases) {
      l.data.emplace(line.key, read_small_case(files, cases_folder(), line));
    }
    return l;
  }();
  return all;
}

// A key that names no case throws; the test fails with the exception.
const SmallCaseData& data_of(std::string_view key) {
  const auto found = loaded().data.find(key);
  if (found == loaded().data.end()) {
    throw std::out_of_range("no small K2 case " + std::string(key));
  }
  return found->second;
}

// The values of an expected file of the kind int, from its words.
std::vector<std::int64_t> int_values(const MatrixFile& file) {
  std::vector<std::int64_t> values;
  values.reserve(file.words.size());
  for (const std::uint64_t word : file.words) {
    values.push_back(static_cast<std::int64_t>(word));
  }
  return values;
}

TEST(SpgemmSmallCaseFiles, EachCaseLoads) {
  EXPECT_EQ(loaded().index.seed, 1U);
  ASSERT_EQ(loaded().index.cases.size(), 63U);
  std::size_t masked = 0;
  for (const SmallCaseLine& line : loaded().index.cases) {
    SCOPED_TRACE(line.key);
    const SmallCaseData& data = data_of(line.key);
    EXPECT_EQ(data.mask.has_value(), line.mask != "none");
    if (data.mask.has_value()) {
      ++masked;
      EXPECT_EQ(data.expected.col_idx.size(), static_cast<std::size_t>(data.mask->entries()));
    }
    // A has values from 1 to 1024 (13.20, 13.21).
    for (const weight_t w : data.a.values()) {
      EXPECT_GE(w, 1.0);
      EXPECT_LE(w, 1024.0);
    }
  }
  EXPECT_EQ(masked, 36U);
}

TEST(SpgemmSmallCaseFiles, IndexHoldsTheCasesOf15_6_1) {
  std::set<std::string> keys;
  for (const SmallCaseLine& line : loaded().index.cases) {
    EXPECT_TRUE(keys.insert(line.key).second) << line.key;
  }
  std::set<std::string> expected;
  for (const Input& input : inputs()) {
    for (const TestSemiringInfo& semiring : test_semirings()) {
      for (const std::string_view mask : input.masks) {
        expected.insert(std::string(input.name) + "/" + std::string(semiring.key) + "/" +
                        std::string(mask));
      }
    }
  }
  EXPECT_EQ(keys, expected);
}

TEST(SpgemmSmallCaseFiles, MatricesHaveTheSizesOf15_6_1) {
  for (const Input& input : inputs()) {
    SCOPED_TRACE(input.name);
    const SmallCaseData& data = data_of(std::string(input.name) + "/plus-times/none");
    EXPECT_EQ(data.a.rows(), input.a_rows);
    EXPECT_EQ(data.a.cols(), input.inner);
    EXPECT_EQ(data.b.rows(), input.inner);
    EXPECT_EQ(data.b.cols(), input.b_cols);
  }
  // square: B is A, the same file (15.6.3), not symmetric, two diagonal
  // entries.
  for (const SmallCaseLine& line : loaded().index.cases) {
    EXPECT_EQ(line.b == line.a, line.key.rfind("square/", 0) == 0) << line.key;
  }
  const SmallCaseData& square = data_of("square/plus-times/none");
  index_t diagonal = 0;
  for (index_t i = 0; i < square.a.rows(); ++i) {
    for (auto k = square.a.row_ptr()[static_cast<std::size_t>(i)];
         k < square.a.row_ptr()[static_cast<std::size_t>(i) + 1]; ++k) {
      diagonal += square.a.col_idx()[static_cast<std::size_t>(k)] == i ? 1 : 0;
    }
  }
  EXPECT_EQ(diagonal, 2);
  // one-entry: A(1, 3) = 6 and B(3, 2) = 7, the content that the public test
  // variant fixed stores (tests/support/spgemm_fixed.hpp).
  const SmallCaseData& one = data_of("one-entry/plus-times/none");
  EXPECT_EQ(one.a.row_ptr()[2] - one.a.row_ptr()[1], 1);
  ASSERT_EQ(one.a.entries(), 1);
  EXPECT_EQ(one.a.col_idx()[0], 3);
  EXPECT_EQ(one.a.values()[0], 6.0);
  ASSERT_EQ(one.b.entries(), 1);
  EXPECT_EQ(one.b.row_ptr()[4] - one.b.row_ptr()[3], 1);
  EXPECT_EQ(one.b.col_idx()[0], 2);
  EXPECT_EQ(one.b.values()[0], 7.0);
  // long-row: row 1 of A is full; one or two entries in each row of B.
  const SmallCaseData& long_row = data_of("long-row/plus-times/none");
  EXPECT_EQ(long_row.a.row_ptr()[2] - long_row.a.row_ptr()[1], 1500);
  for (index_t l = 0; l < long_row.b.rows(); ++l) {
    const auto length = long_row.b.row_ptr()[static_cast<std::size_t>(l) + 1] -
                        long_row.b.row_ptr()[static_cast<std::size_t>(l)];
    EXPECT_TRUE(length == 1 || length == 2) << l;
  }
  // hub: column 1 of A and row 1 of B are full.
  const SmallCaseData& hub = data_of("hub/plus-times/none");
  EXPECT_EQ(hub.b.row_ptr()[2] - hub.b.row_ptr()[1], 40);
  index_t column_1 = 0;
  for (const index_t c : hub.a.col_idx()) {
    column_1 += c == 1 ? 1 : 0;
  }
  EXPECT_EQ(column_1, 40);
  // empty-rows: rows 0, 2, 5 of A and row 1 of B have no entry.
  const SmallCaseData& empty = data_of("empty-rows/plus-times/none");
  for (const std::size_t row : {0U, 2U, 5U}) {
    EXPECT_EQ(empty.a.row_ptr()[row + 1], empty.a.row_ptr()[row]) << row;
  }
  EXPECT_EQ(empty.b.row_ptr()[2], empty.b.row_ptr()[1]);
}

// Each mask file is the mask of its rule for seed 1 (15.6.1).
TEST(SpgemmSmallCaseFiles, EachMaskFileFollowsItsRule) {
  for (const SmallCaseLine& line : loaded().index.cases) {
    if (line.mask == "none") {
      continue;
    }
    SCOPED_TRACE(line.key);
    const SmallCaseData& data = data_of(line.key);
    const CsrMatrix<pattern_t> rule =
        spgemm_mask(line.mask, pattern_view(data.a.view()), data.b.cols(), loaded().index.seed);
    if (!data.mask.has_value()) {
      ADD_FAILURE() << "no mask";
      continue;
    }
    const CsrMatrix<pattern_t>& mask = *data.mask;
    EXPECT_EQ(std::vector<offset_t>(mask.row_ptr().begin(), mask.row_ptr().end()),
              std::vector<offset_t>(rule.row_ptr().begin(), rule.row_ptr().end()));
    EXPECT_EQ(std::vector<index_t>(mask.col_idx().begin(), mask.col_idx().end()),
              std::vector<index_t>(rule.col_idx().begin(), rule.col_idx().end()));
  }
}

// The sum of the values of an expected file of the kind int.
std::int64_t sum_of(const MatrixFile& file) {
  std::int64_t sum = 0;
  for (const std::int64_t v : int_values(file)) {
    sum += v;
  }
  return sum;
}

// True if the result c has an entry outside the mask m.
bool has_entry_outside(const MatrixFile& c, const CsrMatrix<pattern_t>& m) {
  for (std::size_t i = 0; i + 1 < c.row_ptr.size(); ++i) {
    for (auto k = c.row_ptr[i]; k < c.row_ptr[i + 1]; ++k) {
      bool inside = false;
      for (auto p = m.row_ptr()[i]; p < m.row_ptr()[i + 1]; ++p) {
        inside = inside ||
                 m.col_idx()[static_cast<std::size_t>(p)] == c.col_idx[static_cast<std::size_t>(k)];
      }
      if (!inside) {
        return true;
      }
    }
  }
  return false;
}

// <products> of a masked line is the sum of the plus-pair result of the same
// input and mask (15.6.3; DC9.1-1). The items of 11.4 that 15.6.1 names
// exist: a masked plus-pair value 0, an entry of a none result outside the
// random mask, and a plus-pair value of 2 or more.
TEST(SpgemmSmallCaseFiles, ProductsAndTheItemsOf11_4) {
  bool masked_zero = false;
  bool outside_random = false;
  bool two_or_more = false;
  for (const SmallCaseLine& line : loaded().index.cases) {
    SCOPED_TRACE(line.key);
    const std::string input = line.key.substr(0, line.key.find('/'));
    if (line.products.has_value()) {
      EXPECT_EQ(*line.products, sum_of(data_of(input + "/plus-pair/" + line.mask).expected));
    }
    if (line.semiring != "plus-pair") {
      continue;
    }
    for (const std::int64_t v : int_values(data_of(line.key).expected)) {
      masked_zero = masked_zero || (line.mask != "none" && v == 0);
      two_or_more = two_or_more || v >= 2;
    }
    const std::optional<CsrMatrix<pattern_t>>& mask = data_of(line.key).mask;
    if (line.mask == "random" && mask.has_value()) {
      outside_random =
          outside_random || has_entry_outside(data_of(input + "/plus-pair/none").expected, *mask);
    }
  }
  EXPECT_TRUE(masked_zero);
  EXPECT_TRUE(outside_random);
  EXPECT_TRUE(two_or_more);
}

TEST(SpgemmSmallCaseFiles, EachFileBelongsToTheIndex) {
  std::set<std::filesystem::path> named{"cases.txt"};
  for (const SmallCaseLine& line : loaded().index.cases) {
    named.insert(line.a);
    named.insert(line.b);
    named.insert(line.expected);
    if (!line.mask_file.empty()) {
      named.insert(line.mask_file);
    }
  }
  std::size_t count = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(cases_folder())) {
    if (entry.is_regular_file()) {
      const std::filesystem::path relative = entry.path().lexically_relative(cases_folder());
      EXPECT_EQ(named.count(relative), 1U) << relative;
      ++count;
    }
  }
  EXPECT_EQ(count, named.size());
  EXPECT_EQ(count, 93U);  // 17 matrices, 12 masks, 63 expected files, the index (15.6.3)
}

}  // namespace
}  // namespace sagmal::spgemm
