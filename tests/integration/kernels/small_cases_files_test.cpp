// The public small K1 cases in tests/data/cases/spmv (docs/architecture.md,
// 13.20 and 13.21): the folder loads with the reader of the runner, the
// index holds the 95 cases of 13.20, and each file of the folder belongs to
// the index. The test calculates no K1 result (ADR-008, point 1).

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include "sagmal/core/internal/input.hpp"
#include "sagmal/kernels/internal/small_cases.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"
#include "support/test_data.hpp"

namespace {

namespace spmv = sagmal::spmv;

std::filesystem::path cases_folder() {
  return sagmal::testing::test_data_dir() / "cases" / std::string(spmv::small_case_folder);
}

TEST(SmallCasesFiles, EachCaseLoads) {
  const sagmal::FileSystemOpener files;
  const spmv::SmallCaseIndex index = spmv::read_small_case_index(files, cases_folder());
  EXPECT_EQ(index.seed, 1U);
  ASSERT_EQ(index.cases.size(), 95U);
  for (const spmv::SmallCaseLine& line : index.cases) {
    SCOPED_TRACE(line.key);
    const spmv::SmallCaseData data = spmv::read_small_case(files, cases_folder(), line);
    const spmv::TestSemiringInfo* semiring = spmv::find_test_semiring(line.semiring);
    ASSERT_NE(semiring, nullptr);
    const auto rows = static_cast<std::size_t>(data.matrix.rows());
    EXPECT_EQ(data.expected.size(), rows * static_cast<std::size_t>(semiring->words));
    EXPECT_EQ(data.mask.size(), line.mask == "none" ? 0U : rows);
  }
}

TEST(SmallCasesFiles, IndexHoldsTheGridOf13_20) {
  const sagmal::FileSystemOpener files;
  const spmv::SmallCaseIndex index = spmv::read_small_case_index(files, cases_folder());
  std::set<std::string> keys;
  for (const spmv::SmallCaseLine& line : index.cases) {
    EXPECT_TRUE(keys.insert(line.key).second) << line.key;
  }
  std::set<std::string> expected;
  for (const std::string_view input : {"unsymmetric", "wide", "tall", "no-rows", "no-columns",
                                       "empty-rows", "one-entry", "long-row"}) {
    for (const spmv::TestSemiringInfo& semiring : spmv::test_semirings()) {
      for (const std::string_view mask : spmv::small_case_masks) {
        const bool extra = mask == "zeros" || mask == "ones" || mask == "values";
        if (!extra || input == "unsymmetric") {
          expected.insert(std::string(input) + "/" + std::string(semiring.key) + "/" +
                          std::string(mask));
        }
      }
    }
  }
  EXPECT_EQ(keys, expected);
}

TEST(SmallCasesFiles, MatricesHaveTheSizesOf13_20) {
  const sagmal::FileSystemOpener files;
  const spmv::SmallCaseIndex index = spmv::read_small_case_index(files, cases_folder());
  struct Size {
    std::string_view input;
    sagmal::index_t rows, cols;
  };
  for (const Size& size :
       {Size{"unsymmetric", 6, 6}, Size{"wide", 3, 7}, Size{"tall", 7, 3}, Size{"no-rows", 0, 4},
        Size{"no-columns", 3, 0}, Size{"empty-rows", 6, 6}, Size{"one-entry", 5, 5},
        Size{"long-row", 4, 1500}}) {
    SCOPED_TRACE(size.input);
    const std::string key = std::string(size.input) + "/plus-times/none";
    const auto* line = [&]() -> const spmv::SmallCaseLine* {
      for (const spmv::SmallCaseLine& l : index.cases) {
        if (l.key == key) {
          return &l;
        }
      }
      return nullptr;
    }();
    ASSERT_NE(line, nullptr);
    const spmv::SmallCaseData data = spmv::read_small_case(files, cases_folder(), *line);
    EXPECT_EQ(data.matrix.rows(), size.rows);
    EXPECT_EQ(data.matrix.cols(), size.cols);
    if (size.input == "one-entry") {
      EXPECT_EQ(data.matrix.entries(), 1);
    }
    if (size.input == "long-row") {
      EXPECT_EQ(data.matrix.row_ptr()[2] - data.matrix.row_ptr()[1], 1500);
    }
  }
}

TEST(SmallCasesFiles, EachFileBelongsToTheIndex) {
  const sagmal::FileSystemOpener files;
  const spmv::SmallCaseIndex index = spmv::read_small_case_index(files, cases_folder());
  std::set<std::filesystem::path> named{"cases.txt"};
  for (const spmv::SmallCaseLine& line : index.cases) {
    named.insert(line.matrix);
    named.insert(line.x);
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
}

}  // namespace
