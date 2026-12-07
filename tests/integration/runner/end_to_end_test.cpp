// End-to-end tests of the runner (docs/architecture.md, 13.8, 13.10, 13.22,
// 13.23 and 15.3.5): the program sagmal_test_runner as a process, with the
// test variants of test_variants.cpp under the parts spmv and spgemm, on
// graph inputs and on the small cases of tests/data/cases/. The tests of cc
// are in end_to_end_cc_test.cpp.

#include <gtest/gtest.h>
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <filesystem>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "end_to_end_support.hpp"
#include "sagmal/device/internal/session.hpp"
#include "support/csv_rows.hpp"
#include "support/process.hpp"
#include "support/temp_dir.hpp"
#include "support/test_data.hpp"

namespace {

using sagmal::testing::count_text;
using sagmal::testing::CsvRow;
using sagmal::testing::parse_csv;
using sagmal::testing::ProcessResult;
using sagmal::testing::TempDir;
using sagmal::testing::end_to_end::EndToEndTest;
using sagmal::testing::end_to_end::graph_file;
using sagmal::testing::end_to_end::outcomes;

// ---- K1 test variants on a graph (two_triangles.mtx has its .ref file) ----

struct VariantCase {
  std::string variant;
  std::map<std::string, int> outcomes;  // for 10 cases, one repetition
  std::string message;                  // a part of the message of each failed row
};

// The name of the case in the CTest name (gtest_discover_tests).
void PrintTo(const VariantCase& c, std::ostream* out) { *out << c.variant; }

class SpmvVariantTest : public EndToEndTest, public ::testing::WithParamInterface<VariantCase> {};

TEST_P(SpmvVariantTest, GivesItsRows) {
  const VariantCase& c = GetParam();
  const std::vector<CsvRow> rows = rows_of({"--part", "spmv", "--variant", c.variant, "--graph",
                                            graph_file("two_triangles.mtx"), "--repetitions", "1"},
                                           1);
  ASSERT_EQ(rows.size(), 20U);
  EXPECT_EQ(outcomes(rows), c.outcomes);
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("graph"), "two_triangles.mtx");
    EXPECT_EQ(row.at("p_input"), "graph");
    if (row.at("status") == "fail") {
      EXPECT_NE(row.at("message").find(c.message), std::string::npos) << row.at("message");
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Variants, SpmvVariantTest,
    ::testing::Values(
        VariantCase{"throws",
                    {{"kokkos fail exception", 10}, {"seq fail exception", 10}},
                    "a test variant throws on purpose"},
        VariantCase{"throws-int",
                    {{"kokkos fail exception", 10}, {"seq fail exception", 10}},
                    "not a std::exception"},
        // A crash test checks the failure crash, not the message:
        // AddressSanitizer turns SIGSEGV into exit code 1.
        VariantCase{"segv", {{"kokkos fail crash", 10}, {"seq fail crash", 10}}, ""},
        VariantCase{"aborts", {{"kokkos fail crash", 10}, {"seq fail crash", 10}}, ""},
        VariantCase{"exits", {{"kokkos fail crash", 10}, {"seq fail crash", 10}}, ""},
        VariantCase{"no-timer",
                    {{"kokkos fail wrong_result", 10}, {"seq fail wrong_result", 10}},
                    "timer line: 0 kernel calls"},
        VariantCase{"seq-only", {{"kokkos skip ", 10}, {"seq fail wrong_result", 10}}, "K1.2"}),
    [](const ::testing::TestParamInfo<VariantCase>& param) {
      std::string name = param.param.variant;
      for (char& ch : name) {
        ch = ch == '-' ? '_' : ch;
      }
      return name;
    });

TEST_F(EndToEndTest, PrintOfAVariantDoesNotReachTheCsv) {
  const ProcessResult r = run({"--part", "spmv", "--variant", "prints", "--graph",
                               graph_file("two_triangles.mtx"), "--repetitions", "1"});
  EXPECT_EQ(r.code, 1) << r.err;
  EXPECT_EQ(r.out.find("a print of a test variant"), std::string::npos);
  EXPECT_EQ(count_text(r.err, "a print of a test variant"), 20U);
  const std::vector<CsvRow> rows = parse_csv(r.out);
  EXPECT_EQ(rows.size(), 20U);
  EXPECT_EQ(outcomes(rows), (std::map<std::string, int>{{"kokkos fail wrong_result", 10},
                                                        {"seq fail wrong_result", 10}}));
}

TEST_F(EndToEndTest, HangGivesTimeoutRows) {
  const std::vector<CsvRow> rows =
      rows_of({"--part", "spmv", "--variant", "hangs", "--graph", graph_file("two_triangles.mtx"),
               "--case", "plus-times", "--timeout", "1", "--repetitions", "2"},
              1);
  EXPECT_EQ(outcomes(rows),
            (std::map<std::string, int>{{"kokkos fail timeout", 4}, {"seq fail timeout", 4}}));
}

TEST_F(EndToEndTest, InterruptStopsTheRun) {
  const std::filesystem::path out = dir.path() / "out.txt";
  const std::filesystem::path err = dir.path() / "err.txt";
  const pid_t pid =
      sagmal::testing::start_program(SAGMAL_TEST_RUNNER,
                                     {"--part", "spmv", "--variant", "hangs", "--graph",
                                      graph_file("two_triangles.mtx"), "--mode", "seq"},
                                     out, err);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  ::kill(pid, SIGINT);
  const ProcessResult r = sagmal::testing::finish_program(pid, out, err);
  EXPECT_EQ(r.code, 1) << r.err;
  EXPECT_TRUE(parse_csv(r.out).empty()) << r.out;
}

TEST_F(EndToEndTest, ThreadsColumnHoldsTheRealCount) {
  std::vector<std::pair<std::string, std::string>> backends;  // backend, threads option
  if (sagmal::backend_compiled(sagmal::Backend::openmp)) {
    backends.emplace_back("OpenMP", "2");
  }
  if (sagmal::backend_compiled(sagmal::Backend::serial)) {
    backends.emplace_back("Serial", "");
  }
  ASSERT_FALSE(backends.empty());
  for (const auto& [backend, threads] : backends) {
    std::vector<std::string> args{"--part", "spgemm",    "--variant",     "fixed",
                                  "--mode", "kokkos",    "--backend",     backend,
                                  "--case", "one-entry", "--repetitions", "1"};
    if (!threads.empty()) {
      args.insert(args.end(), {"--threads", threads});
    }
    const std::vector<CsvRow> rows = rows_of(args, 0);
    ASSERT_EQ(rows.size(), 3U);  // the three masked cases of one-entry
    for (const CsvRow& row : rows) {
      EXPECT_EQ(row.at("backend"), backend);
      EXPECT_EQ(row.at("threads"), threads.empty() ? "1" : threads);
    }
  }
}

TEST_F(EndToEndTest, CsvFileWithAnotherHeaderIsKept) {
  const std::filesystem::path csv = dir.write_file("other.csv", "a,b\r\n1,2\r\n");
  const ProcessResult r = run({"--part", "spgemm", "--variant", "fixed", "--case", "one-entry",
                               "--repetitions", "1", "--csv", csv.string()});
  EXPECT_EQ(r.code, 1) << r.err;
  EXPECT_NE(r.err.find("the header differs"), std::string::npos) << r.err;
  EXPECT_EQ(TempDir::read_file(csv), "a,b\r\n1,2\r\n");
}

// ---- The small cases (13.22) ----------------------------------------------

TEST_F(EndToEndTest, CallWithoutAGraphRunsAllSmallCases) {
  const ProcessResult r =
      run({"--part", "spmv", "--variant", "no-timer", "--mode", "seq", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 95U);
  std::map<std::string, int> inputs;
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("failure"), "wrong_result");
    EXPECT_EQ(row.at("p_input"), "small");
    EXPECT_EQ(row.at("graph_source"), "file");
    EXPECT_EQ(row.at("seed"), "1");
    EXPECT_FALSE(row.at("graph_hash").empty());
    ++inputs[row.at("graph")];
  }
  EXPECT_EQ(inputs, (std::map<std::string, int>{{"empty-rows.mtx", 10},
                                                {"long-row.mtx", 10},
                                                {"no-columns.mtx", 10},
                                                {"no-rows.mtx", 10},
                                                {"one-entry.mtx", 10},
                                                {"tall.mtx", 10},
                                                {"unsymmetric.mtx", 25},
                                                {"wide.mtx", 10}}));
  EXPECT_NE(r.err.find("[INFO] repeat: sagmal_test_runner --part spmv --variant no-timer "
                       "--mode seq --case unsymmetric/plus-times/none"),
            std::string::npos)
      << r.err;
}

TEST_F(EndToEndTest, CaseSelectsAGroupOfSmallCases) {
  const std::vector<CsvRow> rows = rows_of({"--part", "spmv", "--variant", "seq-only", "--mode",
                                            "seq", "--case", "wide", "--repetitions", "1"},
                                           1);
  ASSERT_EQ(rows.size(), 10U);
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("graph"), "wide.mtx");
    EXPECT_NE(row.at("message").find("K1.2: case wide/"), std::string::npos) << row.at("message");
  }
}

TEST_F(EndToEndTest, SmallCaseOptionsAreChecked) {
  const ProcessResult unknown = run({"--part", "spmv", "--variant", "seq-only", "--case", "nope"});
  EXPECT_EQ(unknown.code, 2);
  EXPECT_NE(unknown.err.find("selects no case"), std::string::npos) << unknown.err;
  EXPECT_EQ(run({"--part", "spmv", "--variant", "seq-only", "--seed", "3"}).code, 2);
}

TEST_F(EndToEndTest, SmallCaseResultFileHasTheFormatOfTheExpectedFile) {
  const std::filesystem::path out = dir.path() / "results";
  std::filesystem::create_directory(out);
  const ProcessResult r =
      run({"--part", "spmv", "--variant", "seq-only", "--mode", "seq", "--case",
           "wide/plus-times/none", "--repetitions", "1", "--result-dir", out.string()});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::string result =
      TempDir::read_file(out / "spmv.seq-only.seq.small.wide.plus-times.none.txt");
  const std::string expected =
      TempDir::read_file(sagmal::testing::test_data_dir() / "cases" / "spmv" / "wide" /
                         "plus-times" / "none.expected.txt");
  // The same first line (kind and length); the rows keep the sentinel 0.5.
  EXPECT_EQ(result.substr(0, result.find('\n')), expected.substr(0, expected.find('\n')));
  EXPECT_EQ(result, "sagmal-vector 1 real 3\n0 0.5\n1 0.5\n2 0.5\n");
}

// ---- K2 (section 15): the variant fixed on a graph file without a .ref ----
// The graph is a copy of two_triangles.mtx in a temporary folder, so no
// reference data exists. The masked rows get skip after T; the rows without
// a mask fail K2.1, because fixed knows only the small input one-entry.

class SpgemmEndToEndTest : public EndToEndTest {
 protected:
  // A copy of two_triangles.mtx in <dir>/<group>/, without its .ref file.
  [[nodiscard]] std::string graph_in(std::string_view group) const {
    const std::filesystem::path folder = dir.path() / group;
    std::filesystem::create_directories(folder);
    const std::filesystem::path file = folder / "two_triangles.mtx";
    std::filesystem::copy_file(graph_file("two_triangles.mtx"), file,
                               std::filesystem::copy_options::overwrite_existing);
    return file.string();
  }
};

// The keys "<p_semiring>/<p_mask>" of the rows of one form, in row order.
std::vector<std::string> keys_of(const std::vector<CsvRow>& rows, std::string_view mode) {
  std::vector<std::string> keys;
  for (const CsvRow& row : rows) {
    if (row.at("mode") == mode) {
      keys.push_back(row.at("p_semiring") + "/" + row.at("p_mask"));
    }
  }
  return keys;
}

// The group rule of 15.3.5 (DC9.1-15): on a graph in a folder large, the
// form seq runs only the cases without a mask.
TEST_F(SpgemmEndToEndTest, LargeGroupRunsTheMaskedCasesOnlyInTheKokkosForm) {
  const std::vector<CsvRow> rows = rows_of({"--part", "spgemm", "--variant", "fixed", "--graph",
                                            graph_in("large"), "--repetitions", "1"},
                                           1);
  EXPECT_EQ(keys_of(rows, "seq"), (std::vector<std::string>{"plus-second/none", "plus-pair/none"}));
  EXPECT_EQ(keys_of(rows, "kokkos"), (std::vector<std::string>{"plus-times/a", "plus-pair/a"}));
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("graph"), "two_triangles.mtx");
    EXPECT_EQ(row.at("p_input"), "graph");
    EXPECT_EQ(row.at("kernel_time_s"), "");
    EXPECT_EQ(row.at("extra"), "");
    EXPECT_EQ(row.at("q_products"), "");  // filled only for an ok row (15.3.6)
    EXPECT_EQ(row.at("q_result_entries"), "");
    if (row.at("p_mask") == "a") {
      EXPECT_EQ(row.at("status"), "skip");
      EXPECT_EQ(row.at("message"), "no reference data for this graph");
    } else {
      EXPECT_EQ(row.at("status"), "fail");
      EXPECT_EQ(row.at("message").rfind("K2.1: ", 0), 0U) << row.at("message");
    }
  }
}

TEST_F(SpgemmEndToEndTest, MediumGroupRunsEachCaseInTheSeqForm) {
  const std::vector<CsvRow> rows = rows_of({"--part", "spgemm", "--variant", "fixed", "--graph",
                                            graph_in("medium"), "--repetitions", "1"},
                                           1);
  EXPECT_EQ(keys_of(rows, "seq"), (std::vector<std::string>{"plus-times/a", "plus-pair/a",
                                                            "plus-second/none", "plus-pair/none"}));
  EXPECT_EQ(keys_of(rows, "kokkos"), (std::vector<std::string>{"plus-times/a", "plus-pair/a"}));
}

// A form whose plan is empty starts no worker and gets one [INFO] line
// (15.3.5; DC9.1-2).
TEST_F(SpgemmEndToEndTest, FormWithoutASelectedCaseStartsNoWorker) {
  const ProcessResult r = run({"--part", "spgemm", "--variant", "fixed", "--graph",
                               graph_in("medium"), "--case", "plus-second", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 1U);
  EXPECT_EQ(rows[0].at("mode"), "seq");
  EXPECT_NE(r.err.find("[INFO] spgemm fixed kokkos: no selected case runs in this form"),
            std::string::npos)
      << r.err;
}

TEST_F(SpgemmEndToEndTest, CaseWithoutARunOfTheFormIsAUsageError) {
  const ProcessResult kokkos =
      run({"--part", "spgemm", "--variant", "fixed", "--graph", graph_in("medium"), "--case",
           "plus-second", "--mode", "kokkos"});
  EXPECT_EQ(kokkos.code, 2) << kokkos.err;
  EXPECT_NE(kokkos.err.find("selects no case with the form kokkos"), std::string::npos)
      << kokkos.err;
  EXPECT_TRUE(kokkos.out.empty()) << kokkos.out;
  const ProcessResult large = run({"--part", "spgemm", "--variant", "fixed", "--graph",
                                   graph_in("large"), "--case", "plus-times", "--mode", "seq"});
  EXPECT_EQ(large.code, 2) << large.err;
  EXPECT_NE(large.err.find("on a graph of the group large, the sequential form runs only the "
                           "cases without a mask (plus-second/none, plus-pair/none)"),
            std::string::npos)
      << large.err;
}

// The full result of K2 (15.6.5): a masked file keeps the sentinel as '.',
// and a result that fails K2.1 gets no file and one warning.
TEST_F(SpgemmEndToEndTest, ResultDirHoldsTheMaskedFilesAndNoFileAfterK21) {
  const std::filesystem::path out = dir.path() / "results";
  std::filesystem::create_directory(out);
  const ProcessResult r =
      run({"--part", "spgemm", "--variant", "fixed", "--graph", graph_in("medium"), "--case",
           "plus-pair", "--repetitions", "1", "--result-dir", out.string()});
  EXPECT_EQ(r.code, 1) << r.err;
  std::string masked = "sagmal-matrix 1 int 6 6\n";
  for (const auto& [i, j] : std::vector<std::pair<int, int>>{{0, 1},
                                                             {0, 2},
                                                             {1, 0},
                                                             {1, 2},
                                                             {2, 0},
                                                             {2, 1},
                                                             {3, 4},
                                                             {3, 5},
                                                             {4, 3},
                                                             {4, 5},
                                                             {5, 3},
                                                             {5, 4}}) {
    masked += std::to_string(i) + " " + std::to_string(j) + " .\n";
  }
  EXPECT_EQ(TempDir::read_file(out / "spgemm.fixed.seq.two_triangles.plus-pair.a.txt"), masked);
  std::size_t files = 0;
  for (const auto& entry : std::filesystem::directory_iterator(out)) {
    EXPECT_EQ(entry.path().filename().string().find("plus-pair.none"), std::string::npos)
        << entry.path().filename();
    ++files;
  }
  EXPECT_EQ(files, 2U);  // plus-pair/a in seq and in kokkos-<default backend>
  // One line from the worker; the summary repeats it with an indent.
  EXPECT_EQ(
      count_text(r.err, "\n[WARN] no result file for case plus-pair/none: the result fails K2.1"),
      1U)
      << r.err;
}

// A Cuda row of K2 has the GPU name, no thread count and both transfer times
// (13.7; 15.5.2). It runs only in a build with Cuda on a computer with a GPU.
TEST_F(SpgemmEndToEndTest, CudaRowHasTheGpuNameAndNoThreads) {
  if (!sagmal::backend_compiled(sagmal::Backend::cuda)) {
    GTEST_SKIP() << "the build has no Cuda";
  }
  const ProcessResult r =
      run({"--part", "spgemm", "--variant", "fixed", "--mode", "kokkos", "--backend", "Cuda",
           "--graph", graph_in("medium"), "--repetitions", "1"});
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 2U) << r.err;
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("backend"), "Cuda");
    EXPECT_EQ(row.at("threads"), "");
    EXPECT_FALSE(row.at("device").empty());
    EXPECT_EQ(row.at("status"), "skip") << row.at("message");
    EXPECT_FALSE(row.at("transfer_in_s").empty());
    EXPECT_FALSE(row.at("transfer_out_s").empty());
  }
}

// The repeat line of 13.11 names the graph as the call gave it. A bare file
// name in the current folder large keeps the group rule of 15.3.5
// (DC9.1-15): the form seq runs only the cases without a mask. A shell sets
// the current folder of the runner.
TEST_F(SpgemmEndToEndTest, BareFileNameInTheFolderLargeKeepsTheGroupRule) {
  static_cast<void>(graph_in("large"));
  const std::string command = "cd '" + (dir.path() / "large").string() + "' && exec '" +
                              std::string(SAGMAL_TEST_RUNNER) +
                              "' --part spgemm --variant fixed --graph two_triangles.mtx "
                              "--repetitions 1";
  const ProcessResult r = sagmal::testing::run_program("/bin/sh", {"-c", command}, dir.path());
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  EXPECT_EQ(keys_of(rows, "seq"), (std::vector<std::string>{"plus-second/none", "plus-pair/none"}));
  EXPECT_EQ(keys_of(rows, "kokkos"), (std::vector<std::string>{"plus-times/a", "plus-pair/a"}));
  EXPECT_NE(r.err.find("--mode seq --graph two_triangles.mtx"), std::string::npos) << r.err;
}

// ---- K2 on the small cases (15.6) ---------------------------------------

// The masked small cases whose mask has no entry (15.6.1): any kernel passes.
bool small_mask_without_entry(const CsvRow& row) {
  const std::string& mask = row.at("p_mask");
  const std::string& input = row.at("graph");
  return (input == "rect.mtx" && mask == "zeros") ||
         ((input == "no-rows.mtx" || input == "no-columns.mtx") && mask == "random");
}

// The keys of the rows of one form, sorted.
std::vector<std::string> sorted_keys(const std::vector<CsvRow>& rows, std::string_view mode) {
  std::vector<std::string> keys = keys_of(rows, mode);
  std::sort(keys.begin(), keys.end());
  return keys;
}

std::filesystem::path spgemm_expected_file(std::string_view semiring, std::string_view mask) {
  return sagmal::testing::test_data_dir() / "cases" / "spgemm" / "one-entry" /
         std::string(semiring) / (std::string(mask) + ".expected.txt");
}

// fixed returns the stored results of one-entry: ok in each form, with the
// quality measures of 15.3.6.
TEST_F(EndToEndTest, SpgemmFixedGetsOkOnOneEntry) {
  const std::vector<CsvRow> rows = rows_of(
      {"--part", "spgemm", "--variant", "fixed", "--case", "one-entry", "--repetitions", "1"}, 0);
  ASSERT_EQ(rows.size(), 9U);
  // The order of the rows is the order of the index; the test sorts.
  EXPECT_EQ(
      sorted_keys(rows, "seq"),
      (std::vector<std::string>{"plus-pair/none", "plus-pair/random", "plus-second/none",
                                "plus-second/random", "plus-times/none", "plus-times/random"}));
  EXPECT_EQ(
      sorted_keys(rows, "kokkos"),
      (std::vector<std::string>{"plus-pair/random", "plus-second/random", "plus-times/random"}));
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("status"), "ok") << row.at("message");
    EXPECT_EQ(row.at("graph"), "one-entry.mtx");
    EXPECT_EQ(row.at("graph_source"), "file");
    EXPECT_EQ(row.at("vertices"), "5");
    EXPECT_EQ(row.at("entries"), "1");
    EXPECT_EQ(row.at("seed"), "1");
    EXPECT_EQ(row.at("p_input"), "small");
    EXPECT_EQ(row.at("kernel_time_s"), "");  // K2 has no counter (15.3.6)
    // One product: A(1, 3) B(3, 2). Without a mask, C has one entry; with the
    // random mask, the result has the 14 entries of the mask (D1).
    EXPECT_EQ(row.at("q_products"), "1");
    EXPECT_EQ(row.at("q_result_entries"), row.at("p_mask") == "none" ? "1" : "14");
  }
}

// A run without a graph runs the 63 cases in the form seq and the 36 masked
// cases in the form kokkos (15.3.5). fixed passes one-entry and the masks
// without an entry; each other row fails with K2.1 or K2.3.
TEST_F(EndToEndTest, SpgemmCallWithoutAGraphRunsAllSmallCases) {
  const ProcessResult r = run({"--part", "spgemm", "--variant", "fixed", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1) << r.err;
  const std::vector<CsvRow> rows = parse_csv(r.out);
  ASSERT_EQ(rows.size(), 99U);
  EXPECT_EQ(keys_of(rows, "seq").size(), 63U);
  EXPECT_EQ(keys_of(rows, "kokkos").size(), 36U);
  std::map<std::string, int> ok;
  for (const CsvRow& row : rows) {
    EXPECT_EQ(row.at("p_input"), "small");
    if (row.at("graph") == "one-entry.mtx" || small_mask_without_entry(row)) {
      EXPECT_EQ(row.at("status"), "ok") << row.at("message");
      ++ok[row.at("mode")];
      continue;
    }
    EXPECT_EQ(row.at("status"), "fail");
    EXPECT_EQ(row.at("failure"), "wrong_result");
    const std::string& message = row.at("message");
    if (row.at("p_mask") == "none") {
      EXPECT_EQ(message.rfind("K2.1: ", 0), 0U) << message;
    } else {
      // The sentinel of 15.2.5 stays in each entry of the mask.
      EXPECT_EQ(message.rfind("K2.3: case ", 0), 0U) << message;
      EXPECT_NE(message.find(row.at("p_semiring") == "plus-pair" ? ", calculated "
                                                                   "-9223372036854775808"
                                                                 : ", calculated 0.5"),
                std::string::npos)
          << message;
    }
  }
  EXPECT_EQ(ok, (std::map<std::string, int>{{"kokkos", 3 + 9}, {"seq", 6 + 9}}));
  EXPECT_NE(r.err.find("[INFO] repeat: sagmal_test_runner --part spgemm --variant fixed --mode "),
            std::string::npos)
      << r.err;
}

// The result files of one-entry are equal to its expected files (15.6.5).
TEST_F(EndToEndTest, SpgemmResultFilesOfOneEntryAreTheExpectedFiles) {
  const std::filesystem::path out = dir.path() / "results";
  std::filesystem::create_directory(out);
  const ProcessResult r = run({"--part", "spgemm", "--variant", "fixed", "--case", "one-entry",
                               "--repetitions", "1", "--result-dir", out.string()});
  EXPECT_EQ(r.code, 0) << r.err;
  const std::string middle = ".small.one-entry.";
  std::set<std::string> seen;
  for (const auto& entry : std::filesystem::directory_iterator(out)) {
    // spgemm.fixed.<mode>.small.one-entry.<semiring>.<mask>.txt
    const std::string name = entry.path().filename().string();
    const std::size_t at = name.find(middle);
    ASSERT_NE(at, std::string::npos) << name;
    const std::string rest = name.substr(at + middle.size());  // <semiring>.<mask>.txt
    const std::size_t dot = rest.find('.');
    const std::string semiring = rest.substr(0, dot);
    const std::string mask = rest.substr(dot + 1, rest.find('.', dot + 1) - dot - 1);
    EXPECT_EQ(TempDir::read_file(entry.path()),
              TempDir::read_file(spgemm_expected_file(semiring, mask)))
        << name;
    std::string label = name.substr(0, at);
    label.append(" ").append(semiring).append("/").append(mask);
    seen.insert(label);
  }
  EXPECT_EQ(seen.size(), 9U);  // 6 in the form seq, 3 in the form kokkos
}

}  // namespace
