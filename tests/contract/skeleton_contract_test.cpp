// The public contract tests of the skeletons (docs/architecture.md,
// section 4, 13.17, 13.22, 13.25, 15.2.6 and 15.6; ADR-008, point 6). The program
// sagmal_skeleton_runner builds from skeletons/ (compile); --list shows the
// variants (registration); each skeleton gets fail with wrong_result on each
// input with work, and never crash, exception or timeout. The tests of the
// skeletons of cc are in skeleton_contract_cc_test.cpp.

#include "skeleton_contract.hpp"

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <vector>

#include "support/csv_rows.hpp"
#include "support/process.hpp"
#include "support/test_data.hpp"

namespace {

using sagmal::testing::CsvRow;
using sagmal::testing::parse_csv;
using sagmal::testing::ProcessResult;
using sagmal::testing::contract::SkeletonContractTest;

// A K1 case without a checked row: the mask zeros, or a matrix without rows
// (13.20). Each other case has one: row 0 of the mask random is 1 for seed 1
// (13.15), and the masks ones and values follow it.
bool has_checked_row(const CsvRow& row) {
  return row.at("p_mask") != "zeros" && row.at("graph") != "no-rows.mtx";
}

TEST_F(SkeletonContractTest, ListShowsEachSkeleton) {
  const ProcessResult r = run({"--list"});
  EXPECT_EQ(r.code, 0) << r.err;
  for (const std::string_view line :
       {"spmv main seq_and_kokkos\n", "spgemm main seq_and_kokkos\n"}) {
    EXPECT_NE(r.out.find(line), std::string::npos) << r.out;
  }
}

TEST_F(SkeletonContractTest, SpmvSkeletonFailsEachSmallCaseWithAWork) {
  const ProcessResult r = run({"--part", "spmv", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 190U);  // 95 cases, 2 forms
  int ok = 0;
  for (const CsvRow& row : rows) {
    if (has_checked_row(row)) {
      EXPECT_EQ(row.at("status"), "fail") << row.at("p_semiring") << " " << row.at("graph");
      EXPECT_EQ(row.at("failure"), "wrong_result") << row.at("message");
      EXPECT_EQ(row.at("message").rfind("K1.2: case ", 0), 0U) << row.at("message");
    } else {
      EXPECT_EQ(row.at("status"), "ok") << row.at("message");
      ++ok;
    }
  }
  EXPECT_EQ(ok, 2 * (5 + 10));  // unsymmetric with zeros (5), no-rows (10); 2 forms
}

TEST_F(SkeletonContractTest, SpmvSkeletonFailsOnAGraphWithReferenceData) {
  const ProcessResult r =
      run({"--part", "spmv", "--repetitions", "1", "--graph",
           (sagmal::testing::test_data_dir() / "graphs" / "two_triangles.mtx").string()});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 20U);  // 10 cases, 2 forms
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("status"), "fail");
    EXPECT_EQ(row.at("failure"), "wrong_result") << row.at("message");
  }
}

// The masked small K2 cases whose mask has no entry (15.6.1): rect with the
// mask zeros, no-rows and no-columns with the mask random. Each other small
// case checks an entry or a structure, so the skeleton fails it.
bool spgemm_case_without_check(const CsvRow& row) {
  const std::string& mask = row.at("p_mask");
  const std::string& input = row.at("graph");
  return (input == "rect.mtx" && mask == "zeros") ||
         ((input == "no-rows.mtx" || input == "no-columns.mtx") && mask == "random");
}

TEST_F(SkeletonContractTest, SpgemmSkeletonFailsEachSmallCaseWithAWork) {
  const ProcessResult r = run({"--part", "spgemm", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 99U);  // 63 cases in the form seq, 36 masked in kokkos
  int ok = 0;
  for (const CsvRow& row : rows) {
    if (spgemm_case_without_check(row)) {
      EXPECT_EQ(row.at("status"), "ok") << row.at("message");
      ++ok;
      continue;
    }
    EXPECT_EQ(row.at("status"), "fail") << row.at("p_semiring") << " " << row.at("graph");
    EXPECT_EQ(row.at("failure"), "wrong_result") << row.at("message");
    // Without a mask the empty CsrResult fails K2.1; with a mask the
    // sentinel stays and fails K2.3 (15.2.6).
    EXPECT_EQ(row.at("message").rfind(row.at("p_mask") == "none" ? "K2.1: " : "K2.3: case ", 0), 0U)
        << row.at("message");
  }
  EXPECT_EQ(ok, 2 * 9);  // 3 inputs, 3 semirings; 2 forms
}

TEST_F(SkeletonContractTest, SpgemmSkeletonFailsOnAGraphWithReferenceData) {
  const ProcessResult r =
      run({"--part", "spgemm", "--repetitions", "1", "--graph",
           (sagmal::testing::test_data_dir() / "graphs" / "two_triangles.mtx").string()});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 6U);  // 4 cases in the form seq, 2 masked in kokkos (15.3.5)
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("status"), "fail") << row.at("message");
    EXPECT_EQ(row.at("failure"), "wrong_result") << row.at("message");
    EXPECT_EQ(row.at("message").rfind(row.at("p_mask") == "none" ? "K2.1: " : "K2.3: case ", 0), 0U)
        << row.at("message");
  }
}

}  // namespace
