// Tests of Log and its summary (rules/layer-0/terminal-output.md;
// docs/architecture.md, 13.10).

#include "sagmal/core/internal/log.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <ios>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "support/failing_streambuf.hpp"

namespace sagmal {
namespace {

TEST(Log, MarkerLinesExact) {
  std::ostringstream err;
  Log log(err);
  log.info("i");
  log.ok("o");
  log.skip("s");
  log.warn("w");
  log.fail("f");
  EXPECT_EQ(err.str(), "[INFO] i\n[OK] o\n[SKIP] s\n[WARN] w\n[FAIL] f\n");
  EXPECT_EQ(marker_text(Marker::ok), "[OK]");
  EXPECT_EQ(marker_text(Marker::fail), "[FAIL]");
  EXPECT_EQ(marker_text(Marker::warn), "[WARN]");
  EXPECT_EQ(marker_text(Marker::info), "[INFO]");
  EXPECT_EQ(marker_text(Marker::skip), "[SKIP]");
}

TEST(Log, NonAsciiReplaced) {
  std::ostringstream err;
  Log log(err);
  log.warn("caf\xc3\xa9\nnext");
  EXPECT_EQ(err.str(), "[WARN] caf???next\n");
  std::ostringstream summary;
  log.print_summary(summary);
  EXPECT_NE(summary.str().find("  [WARN] caf???next\n"), std::string::npos);
}

TEST(Log, CollectsWarningsAndErrorsInOrder) {
  std::ostringstream err;
  Log log(err);
  log.warn("w1");
  log.fail("e1");
  log.warn("w2");
  log.fail("e2");
  EXPECT_EQ(log.warnings(), (std::vector<std::string>{"w1", "w2"}));
  EXPECT_EQ(log.errors(), (std::vector<std::string>{"e1", "e2"}));
}

TEST(Log, InfoOkSkipNotCollected) {
  std::ostringstream err;
  Log log(err);
  log.info("i");
  log.ok("o");
  log.skip("s");
  EXPECT_TRUE(log.warnings().empty());
  EXPECT_TRUE(log.errors().empty());
}

TEST(Log, SummaryExactWithWarningsAndErrors) {
  std::ostringstream err;
  Log log(err);
  log.warn("graph 'g.mtx': 2 self-loops removed");
  log.fail("variant a failed");
  log.fail("variant b failed");
  std::ostringstream out;
  log.print_summary(out);
  EXPECT_EQ(out.str(),
            "\n=== EXECUTION SUMMARY ===\n"
            "\nWarnings (1):\n"
            "  [WARN] graph 'g.mtx': 2 self-loops removed\n"
            "\nErrors (2):\n"
            "  [FAIL] variant a failed\n"
            "  [FAIL] variant b failed\n");
}

TEST(Log, SummaryOnlyWarnings) {
  std::ostringstream err;
  Log log(err);
  log.warn("w");
  std::ostringstream out;
  log.print_summary(out);
  EXPECT_EQ(out.str(), "\n=== EXECUTION SUMMARY ===\n\nWarnings (1):\n  [WARN] w\n");
}

TEST(Log, SummaryOkWithoutProblems) {
  std::ostringstream err;
  Log log(err);
  log.info("i");
  std::ostringstream out;
  log.print_summary(out);
  EXPECT_EQ(out.str(), "\n=== EXECUTION SUMMARY ===\n\n[OK] No warnings or errors\n");
}

TEST(Log, ExitCode) {
  std::ostringstream err;
  Log log(err);
  EXPECT_EQ(log.exit_code(), 0);
  log.warn("w");
  EXPECT_EQ(log.exit_code(), 0);
  log.fail("f");
  EXPECT_EQ(log.exit_code(), 1);
}

TEST(Log, FailedStreamSetsOutputFailed) {
  testing::FailingStreambuf buffer;
  buffer.fail_writes(true);
  std::ostream err(&buffer);
  Log log(err);
  EXPECT_FALSE(log.output_failed());
  EXPECT_NO_THROW(log.info("i"));
  EXPECT_TRUE(log.output_failed());
  EXPECT_EQ(log.exit_code(), 1);
}

TEST(Log, StreamWithExceptionsDoesNotThrow) {
  testing::FailingStreambuf buffer;
  buffer.fail_writes(true);
  std::ostream err(&buffer);
  err.exceptions(std::ios_base::badbit);
  Log log(err);
  EXPECT_NO_THROW(log.warn("w"));
  EXPECT_TRUE(log.output_failed());
  EXPECT_EQ(log.warnings().size(), 1U);
}

TEST(Log, FlushesEachLine) {
  testing::FailingStreambuf buffer;
  std::ostream err(&buffer);
  Log log(err);
  log.info("a");
  log.info("b");
  EXPECT_EQ(buffer.written(), "[INFO] a\n[INFO] b\n");
  EXPECT_EQ(buffer.syncs(), 2);
}

struct Forwarded {
  Marker marker;
  std::string message;
  friend bool operator==(const Forwarded&, const Forwarded&) = default;
};

TEST(Log, ForwardTakesWarnAndFailOnly) {
  std::ostringstream err;
  std::vector<Forwarded> forwarded;
  Log log(err, [&forwarded](Marker marker, std::string_view message) {
    forwarded.push_back(Forwarded{marker, std::string(message)});
  });
  log.info("i");
  log.warn("w");
  log.fail("f");
  log.skip("s");
  log.ok("o");
  EXPECT_EQ(err.str(), "[INFO] i\n[SKIP] s\n[OK] o\n");
  EXPECT_EQ(forwarded, (std::vector<Forwarded>{{Marker::warn, "w"}, {Marker::fail, "f"}}));
  EXPECT_EQ(log.warnings(), (std::vector<std::string>{"w"}));
  EXPECT_EQ(log.errors(), (std::vector<std::string>{"f"}));
}

TEST(Log, SetForwardAndClear) {
  std::ostringstream err;
  int calls = 0;
  Log log(err);
  log.set_forward([&calls](Marker /*marker*/, std::string_view /*message*/) { ++calls; });
  log.warn("a");
  log.set_forward({});
  log.warn("b");
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(err.str(), "[WARN] b\n");
}

TEST(Log, ForwardExceptionReachesCaller) {
  std::ostringstream err;
  Log log(err, [](Marker /*marker*/, std::string_view /*message*/) {
    throw std::runtime_error("channel closed");
  });
  EXPECT_THROW(log.fail("f"), std::runtime_error);
}

TEST(Log, OnceKeepsEachTextOnce) {
  std::ostringstream err;
  Log log(err);
  log.warn_once("g.mtx: 2 self-loops removed");
  log.warn_once("g.mtx: 2 self-loops removed");
  log.warn_once("other");
  log.fail_once("e");
  log.fail_once("e");
  EXPECT_EQ(err.str(), "[WARN] g.mtx: 2 self-loops removed\n[WARN] other\n[FAIL] e\n");
  EXPECT_EQ(log.warnings(), (std::vector<std::string>{"g.mtx: 2 self-loops removed", "other"}));
  EXPECT_EQ(log.errors(), (std::vector<std::string>{"e"}));
}

TEST(Log, PrintKeepsNothingKeepPrintsNothing) {
  std::ostringstream err;
  Log log(err);
  log.print(Marker::fail, "spmv main seq wide/plus-times/none: K1.2");
  EXPECT_EQ(err.str(), "[FAIL] spmv main seq wide/plus-times/none: K1.2\n");
  EXPECT_TRUE(log.errors().empty());
  EXPECT_EQ(log.exit_code(), 0);
  log.keep(Marker::fail, "case failed 3 times");
  log.keep(Marker::warn, "6 runs got skip");
  EXPECT_EQ(err.str(), "[FAIL] spmv main seq wide/plus-times/none: K1.2\n");
  EXPECT_EQ(log.errors(), (std::vector<std::string>{"case failed 3 times"}));
  EXPECT_EQ(log.warnings(), (std::vector<std::string>{"6 runs got skip"}));
  EXPECT_EQ(log.exit_code(), 1);
  EXPECT_THROW(log.keep(Marker::info, "x"), std::invalid_argument);
}

TEST(Log, SummaryWithTotals) {
  std::ostringstream err;
  Log log(err);
  log.warn("w");
  log.fail("f");
  std::ostringstream summary;
  log.print_summary(summary, RunTotals{30, 20, 8, 2, std::chrono::milliseconds(12400)});
  EXPECT_EQ(summary.str(),
            "\n=== EXECUTION SUMMARY ===\n\nWarnings (1):\n  [WARN] w\n\nErrors (1):\n"
            "  [FAIL] f\n\nRuns: 30 total, 20 passed, 8 failed, 2 skipped\nDuration: 12 s\n");
}

TEST(Log, SummaryWithTotalsAndNoProblems) {
  std::ostringstream err;
  const Log log(err);
  std::ostringstream summary;
  log.print_summary(summary, RunTotals{3, 3, 0, 0, std::chrono::milliseconds(600)});
  EXPECT_EQ(summary.str(),
            "\n=== EXECUTION SUMMARY ===\n\n[OK] No warnings or errors\n\n"
            "Runs: 3 total, 3 passed, 0 failed, 0 skipped\nDuration: 1 s\n");
}
}  // namespace
}  // namespace sagmal
