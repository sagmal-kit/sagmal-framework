// Unit tests of the repeat line and the summary (docs/architecture.md,
// 13.10 and 13.11; DC 17, DC 18).

#include "runner/repeat.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "runner/options_parser.hpp"
#include "runner/summary.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/verdict.hpp"

namespace sagmal {
namespace {

RunOptions parse(std::vector<std::string_view> args) {
  return runner::parse_command_line(args).options;
}

PlannedCase case_of(std::string key) { return PlannedCase{std::move(key), {}, std::nullopt}; }

TEST(Repeat, KokkosRunOnAGraphFile) {
  const RunOptions o = parse({"--part", "spmv", "--mode", "all", "--backend", "OpenMP", "--threads",
                              "4", "--graph", "/home/student/graphs/roadNet-CA.csrbin", "--csv",
                              "/tmp/out.csv", "--result-dir", "/tmp/res", "--timeout", "30"});
  EXPECT_EQ(repeat_arguments(o, "main", Mode::kokkos, case_of("plus-times/random"),
                             "/home/student/build/runner"),
            "runner --part spmv --variant main --mode kokkos --backend OpenMP --threads 4 --graph "
            "roadNet-CA.csrbin --case plus-times/random --seed 1");
}

TEST(Repeat, SeqRunLeavesOutBackendAndThreads) {
  const RunOptions o = parse({"--part", "spmv", "--backend", "OpenMP", "--threads", "4", "--graph",
                              "g.mtx", "--seed", "7", "--repetitions", "5"});
  EXPECT_EQ(repeat_arguments(o, "main", Mode::seq, case_of("min-plus/none"), "runner"),
            "runner --part spmv --variant main --mode seq --graph g.mtx --case min-plus/none "
            "--repetitions 5 --seed 7");
}

TEST(Repeat, SmallCaseHasNoGraphOption) {
  const RunOptions o = parse({"--part", "spmv"});
  EXPECT_EQ(repeat_arguments(o, "main", Mode::seq, case_of("wide/min-second/random"), "./runner"),
            "runner --part spmv --variant main --mode seq --case wide/min-second/random");
}

TEST(Repeat, GeneratorReferenceAndParams) {
  const RunOptions o =
      parse({"--part", "fastsv", "--generator", "path:n=5", "--reference", "/data/ref/path.ref"});
  const std::string line =
      repeat_arguments(o, "main", Mode::seq, case_of("graph"), "runner", false);
  EXPECT_EQ(line.find("/data"), std::string::npos);
  EXPECT_NE(line.find("--generator path:n=5"), std::string::npos);
  EXPECT_NE(line.find("--reference path.ref"), std::string::npos);
  EXPECT_EQ(line.find("--case"), std::string::npos);
}

TEST(Summary, CountsAndExitCodeOfSkipRowsOnly) {
  std::ostringstream err;
  Log log(err);
  RunSummary summary(log, parse({"--part", "spmv"}), "runner");
  const PlannedCase c = case_of("a");
  summary.add(RowVerdict{"main", Mode::seq, Backend::serial, &c, Status::ok, Failure::none, ""});
  summary.add(RowVerdict{"main", Mode::kokkos, Backend::openmp, &c, Status::skip, Failure::none,
                         "no reference data for this graph"});
  std::ostringstream out;
  summary.print(out, std::chrono::milliseconds(12600));
  EXPECT_EQ(log.exit_code(), 0);  // DC 17
  EXPECT_NE(out.str().find("[WARN] 1 run got skip: no reference data for this graph; a skipped "
                           "run is not a passed run"),
            std::string::npos);
  EXPECT_NE(out.str().find("Runs: 2 total, 1 passed, 0 failed, 1 skipped"), std::string::npos);
  EXPECT_NE(out.str().find("Duration: 13 s"), std::string::npos);
  EXPECT_EQ(summary.totals().skipped, 1);
}

TEST(Summary, FailedCaseIsPrintedOnceWithItsRepeatLine) {
  std::ostringstream err;
  Log log(err);
  RunSummary summary(log, parse({"--part", "spmv", "--graph", "g.mtx"}), "runner");
  const PlannedCase c = case_of("plus-times/none");
  for (int r = 0; r < 3; ++r) {
    summary.add(RowVerdict{"main", Mode::kokkos, Backend::openmp, &c, Status::fail,
                           Failure::wrong_result, r == 2 ? "other" : "K1.2: row 4"});
  }
  const std::string text = err.str();
  EXPECT_EQ(text,
            "[FAIL] spmv main kokkos OpenMP plus-times/none: K1.2: row 4\n"
            "[INFO] repeat: runner --part spmv --variant main --mode kokkos --graph g.mtx --case "
            "plus-times/none --seed 1\n");
  std::ostringstream out;
  summary.print(out, std::chrono::seconds(1));
  EXPECT_NE(out.str().find("spmv main kokkos OpenMP plus-times/none: K1.2: row 4 (2 repetitions)"),
            std::string::npos);
  EXPECT_NE(out.str().find("spmv main kokkos OpenMP plus-times/none: other (1 repetition)"),
            std::string::npos);
  EXPECT_EQ(log.exit_code(), 1);
}

TEST(Summary, CaseLabel) {
  EXPECT_EQ(case_label("spmv", "main", Mode::seq, Backend::openmp, "a/b"), "spmv main seq a/b");
  EXPECT_EQ(case_label("sv", "x", Mode::kokkos, Backend::serial, "graph"),
            "sv x kokkos Serial graph");
}

}  // namespace
}  // namespace sagmal
