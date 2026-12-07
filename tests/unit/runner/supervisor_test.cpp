// Unit tests of the supervisor with a fake launcher (docs/architecture.md,
// 13.8 and 13.10; DC 14, DC 16, DC 17, DC 18; the plan of each form of
// 15.3.5). No process starts.

#include "runner/supervisor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "runner_fakes.hpp"
#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/registry/internal/registry.hpp"
#include "support/fake_clock.hpp"
#include "support/memory_opener.hpp"

namespace sagmal {
namespace {

using testing::eof;
using testing::kernel_part;
using testing::line;
using testing::msg;
using testing::problem_part;
using testing::row_fields;
using testing::Script;

void no_driver(WorkerContext& /*context*/) {}

// A K2 part in the form of 15.3.5: two masked cases in both forms, then two
// cases without a mask in the form seq only (DC9.1-2).
std::vector<PlannedCase> spgemm_cases(const RunOptions& options, const InputOpener& /*files*/,
                                      const std::filesystem::path& /*cases_dir*/) {
  struct Key {
    const char* semiring;
    const char* mask;
    Forms forms;
  };
  std::vector<PlannedCase> cases;
  for (const Key& key :
       {Key{"plus-times", "a", seq_and_kokkos}, Key{"plus-pair", "a", seq_and_kokkos},
        Key{"plus-second", "none", seq_only}, Key{"plus-pair", "none", seq_only}}) {
    PlannedCase c;
    c.key = std::string(key.semiring) + "/" + key.mask;
    c.params = {std::string(key.semiring), std::string(key.mask), std::string("graph")};
    c.forms = key.forms;
    cases.push_back(std::move(c));
  }
  return select_cases(std::move(cases), options.case_key);
}

const PartInfo spgemm_part{"spgemm", testing::kernel_columns, false, &spgemm_cases};

std::string backend_text(Mode mode) {
  return mode == Mode::seq ? std::string(backend_name(Backend::automatic))
                           : std::string(backend_name(default_backend()));
}

// The script of a worker that passes each run (or gives `status`).
Script passing(const PartInfo& part, std::string_view variant, Mode mode, std::size_t runs,
               std::string_view status = "ok", std::string_view failure = "",
               std::string_view message = "") {
  Script s;
  s.steps.push_back(
      line(msg(MessageTag::hello, {"1", std::string(part.name), std::string(variant),
                                   std::string(mode_name(mode)), backend_text(mode)})));
  s.steps.push_back(
      line(msg(MessageTag::identity, {"g.mtx", "file", "", "00000000000000ab", "4", "8", "", ""})));
  for (std::size_t k = 0; k < runs; ++k) {
    s.steps.push_back(line(msg(MessageTag::begin, {std::to_string(k)})));
    s.steps.push_back(line(msg(MessageTag::row, row_fields(part, k, status, failure, message))));
  }
  s.steps.push_back(line(msg(MessageTag::end)));
  s.steps.push_back(eof());
  return s;
}

std::vector<std::string> hello_and_identity(const PartInfo& part, std::string_view variant,
                                            Mode mode) {
  return {msg(MessageTag::hello, {"1", std::string(part.name), std::string(variant),
                                  std::string(mode_name(mode)), backend_text(mode)}),
          msg(MessageTag::identity, {"g.mtx", "file", "", "00000000000000ab", "4", "8", "", ""})};
}

Script steps_of(const std::vector<std::string>& lines) {
  Script s;
  for (const std::string& l : lines) {
    s.steps.push_back(line(l));
  }
  s.steps.push_back(eof());
  return s;
}

class SupervisorTest : public ::testing::Test {
 protected:
  SupervisorTest() {
    registry.add(VariantEntry{&kernel_part, "main", seq_and_kokkos, &no_driver});
    registry.add(VariantEntry{&kernel_part, "seqonly", seq_only, &no_driver});
    registry.add(VariantEntry{&problem_part, "main", seq_and_kokkos, &no_driver});
    options.part = "spmv";
    options.variants = {"main"};
    options.mode = Mode::seq;
    options.repetitions = 1;
    options.graph = GraphSource{std::filesystem::path("/data/g.mtx")};
  }

  int run() {
    Supervisor supervisor(registry, launcher, writers, files, clock, log, info, "/cases", summary);
    return supervisor.run(options, "/home/student/build/runner");
  }

  [[nodiscard]] std::string field(std::size_t row, std::string_view column) const {
    return writers.field(row, column);
  }
  [[nodiscard]] bool printed(std::string_view text) const {
    return err.str().find(text) != std::string::npos;
  }
  [[nodiscard]] bool in_summary(std::string_view text) const {
    return summary.str().find(text) != std::string::npos;
  }
  // True if worker number `worker` got the argument.
  [[nodiscard]] bool has_arg(std::size_t worker, std::string_view arg) const {
    const auto& args = launcher.records.at(worker).args;
    return std::find(args.begin(), args.end(), arg) != args.end();
  }

  Registry registry;
  testing::FakeLauncher launcher;
  testing::MemoryWriterFactory writers;
  testing::MemoryOpener files;
  testing::FakeClock clock;
  std::ostringstream err;
  std::ostringstream summary;
  Log log{err};
  BuildInfo info{"0.1.0", "unknown", "GNU 15.2.0", "Debug", "5.2.2"};
  RunOptions options;
};

TEST_F(SupervisorTest, PassingWorkerGivesItsRowsAndExitCodeZero) {
  launcher.add(passing(kernel_part, "main", Mode::seq, 2));
  EXPECT_EQ(run(), 0);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(writers.opened, 1);
  EXPECT_EQ(field(0, "status"), "ok");
  EXPECT_EQ(field(1, "part"), "spmv");
  EXPECT_TRUE(printed("[INFO] spmv main seq: 2 runs"));
  EXPECT_TRUE(in_summary("Runs: 2 total, 2 passed, 0 failed, 0 skipped"));
  EXPECT_TRUE(in_summary("[OK] No warnings or errors"));
}

TEST_F(SupervisorTest, WorkerArgumentsAreTheOptionsOfOneForm) {
  options.mode = Mode::all;
  options.threads = 4;
  launcher.add(passing(kernel_part, "main", Mode::seq, 2));
  launcher.add(passing(kernel_part, "main", Mode::kokkos, 2));
  EXPECT_EQ(run(), 0);
  ASSERT_EQ(launcher.records.size(), 2U);
  const auto& seq = launcher.records[0].args;
  const auto has = [](const std::vector<std::string>& args, std::string_view arg) {
    return std::find(args.begin(), args.end(), arg) != args.end();
  };
  EXPECT_TRUE(has(seq, "--mode=seq"));
  EXPECT_TRUE(has(seq, "--worker"));
  EXPECT_TRUE(has(seq, "--channel=3"));
  EXPECT_TRUE(has(seq, "--variant=main"));
  EXPECT_TRUE(has(seq, "--graph=/data/g.mtx"));  // full paths for the worker
  const auto& kokkos = launcher.records[1].args;
  EXPECT_TRUE(has(kokkos, "--mode=kokkos"));
  EXPECT_TRUE(has(kokkos, "--backend=" + std::string(backend_name(default_backend()))));
  EXPECT_TRUE(printed("[INFO] spmv main kokkos " + std::string(backend_name(default_backend())) +
                      " 4 threads: 2 runs"));
  EXPECT_EQ(writers.rows.size(), 4U);
}

TEST_F(SupervisorTest, FormNotStatedGivesSkipRowsAndExitCodeZero) {
  options.variants = {"seqonly"};
  options.mode = Mode::all;
  launcher.add(passing(kernel_part, "seqonly", Mode::seq, 2));
  EXPECT_EQ(run(), 0);  // DC 17
  ASSERT_EQ(writers.rows.size(), 4U);
  EXPECT_EQ(launcher.records.size(), 1U);
  EXPECT_EQ(field(2, "status"), "skip");
  EXPECT_EQ(field(2, "mode"), "kokkos");
  EXPECT_EQ(field(2, "message"), "the variant does not supply the Kokkos form");
  EXPECT_EQ(field(2, "graph"), "g.mtx");
  EXPECT_EQ(field(2, "time_s"), "");
  EXPECT_TRUE(
      in_summary("2 runs got skip: the variant does not supply the Kokkos form; a "
                 "skipped run is not a passed run"));
  EXPECT_FALSE(in_summary("No warnings or errors"));
  EXPECT_TRUE(in_summary("Runs: 4 total, 2 passed, 0 failed, 2 skipped"));
}

TEST_F(SupervisorTest, SignalInARunGivesCrashRows) {
  options.repetitions = 2;  // four runs
  auto lines = hello_and_identity(kernel_part, "main", Mode::seq);
  lines.push_back(msg(MessageTag::begin, {"0"}));
  lines.push_back(msg(MessageTag::row, row_fields(kernel_part, 0, "ok", "", "")));
  lines.push_back(msg(MessageTag::begin, {"1"}));
  Script s = steps_of(lines);
  s.status = ExitStatus{std::nullopt, 11};
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  ASSERT_EQ(writers.rows.size(), 4U);
  EXPECT_EQ(field(0, "status"), "ok");
  EXPECT_EQ(field(1, "failure"), "crash");
  EXPECT_EQ(field(1, "message"), "the worker ended with signal 11 (SIGSEGV) in this run");
  EXPECT_EQ(field(2, "message"), "not run: the worker ended in case plus-times/none, repetition 1");
  EXPECT_EQ(field(3, "failure"), "crash");
  // The rows after the identity carry its graph columns.
  EXPECT_EQ(field(1, "graph_hash"), "00000000000000ab");
  EXPECT_EQ(field(1, "vertices"), "4");
  EXPECT_TRUE(printed("[FAIL] spmv main seq plus-times/none: the worker ended with signal 11"));
  EXPECT_TRUE(
      printed("[INFO] repeat: runner --part spmv --variant main --mode seq --graph g.mtx "
              "--case plus-times/none --repetitions 2 --seed 1"));
  EXPECT_FALSE(printed("/data/"));
  EXPECT_FALSE(printed("/home/"));
}

TEST_F(SupervisorTest, CrashBeforeTheFirstRunNamesTheInput) {
  Script s = steps_of({hello_and_identity(kernel_part, "main", Mode::seq).front()});
  s.status = ExitStatus{std::nullopt, 9};
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(0, "message"),
            "not run: the worker ended with signal 9 (SIGKILL) while it read the input");
  EXPECT_EQ(field(1, "message"), field(0, "message"));
  EXPECT_EQ(field(0, "graph_hash"), "");  // before identity
  EXPECT_EQ(field(0, "graph"), "g.mtx");  // from the options
}

TEST_F(SupervisorTest, ExitCodeZeroWithoutEndIsACrash) {
  auto lines = hello_and_identity(kernel_part, "main", Mode::seq);
  lines.push_back(msg(MessageTag::begin, {"0"}));
  launcher.add(steps_of(lines));
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(field(0, "failure"), "crash");
  EXPECT_EQ(field(0, "message"), "the worker ended with exit code 0 before its end message");
}

TEST_F(SupervisorTest, AllRowsWithoutEndIsACrashBetweenRuns) {
  Script s = passing(kernel_part, "main", Mode::seq, 1);
  s.steps.erase(s.steps.end() - 2);  // no end message
  s.status = ExitStatus{std::nullopt, 6};
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(1, "message"),
            "not run: the worker ended after case plus-times/none, repetition 0");
}

TEST_F(SupervisorTest, DeadlineGivesTimeoutRowsAndTerminates) {
  options.timeout_s = 600.0;
  auto lines = hello_and_identity(kernel_part, "main", Mode::seq);
  lines.push_back(msg(MessageTag::begin, {"0"}));
  Script s;
  for (const auto& l : lines) {
    s.steps.push_back(line(l));
  }
  s.steps.push_back(testing::deadline());
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  EXPECT_EQ(field(0, "failure"), "timeout");
  EXPECT_EQ(field(0, "message"), "the worker reached the time limit of 600 s in this run");
  EXPECT_EQ(field(1, "message"),
            "not run: the worker reached the time limit of 600 s in case plus-times/none, "
            "repetition 0");
}

TEST_F(SupervisorTest, NoExitAfterTheChannelEndIsATimeout) {
  Script s = steps_of(hello_and_identity(kernel_part, "main", Mode::seq));
  s.exits = false;
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  EXPECT_EQ(field(0, "failure"), "timeout");
}

TEST_F(SupervisorTest, BrokenMessagesEndTheWorkerAsACrash) {
  const auto base = hello_and_identity(kernel_part, "main", Mode::seq);
  const std::vector<std::vector<std::string>> broken{
      {"garbage"},
      {base[1]},  // identity before hello
      {msg(MessageTag::hello, {"1", "spmv", "other", "seq", "auto"})},
      {msg(MessageTag::hello, {"2", "spmv", "main", "seq", "auto"})},
      {base[0], base[0]},
      {base[0], base[1], base[1]},
      {base[0], msg(MessageTag::row, row_fields(kernel_part, 0, "ok", "", ""))},
      {base[0], msg(MessageTag::begin, {"2"})},
      {base[0], msg(MessageTag::begin, {"x"})},
      {base[0], msg(MessageTag::begin, {"0"}), msg(MessageTag::begin, {"1"})},
      {base[0], msg(MessageTag::begin, {"0"}), msg(MessageTag::row, {"0", "ok"})},
      {base[0], msg(MessageTag::begin, {"0"}),
       msg(MessageTag::row, row_fields(kernel_part, 0, "good", "", ""))},
      {base[0], msg(MessageTag::begin, {"0"}),
       msg(MessageTag::row, row_fields(kernel_part, 0, "fail", "oops", ""))},
      {base[0], msg(MessageTag::begin, {"0"}),
       msg(MessageTag::row, row_fields(kernel_part, 1, "ok", "", ""))},
      {base[0], msg(MessageTag::end)},
      {base[0], msg(MessageTag::stop, {"other", "x"})},
      {base[0], msg(MessageTag::begin, {"0"}), msg(MessageTag::stop, {"input", "x"})},
      {base[0], msg(MessageTag::identity, {"", "file", "", "", "", "", "", ""})},
      {base[0], msg(MessageTag::identity, {"g", "web", "", "", "", "", "", ""})},
      {base[0], msg(MessageTag::identity, {"g", "file", "", "zz", "", "", "", ""})},
      {base[0], msg(MessageTag::identity, {"g", "file", "", "", "-1", "", "", ""})},
  };
  for (const auto& lines : broken) {
    writers.rows.clear();
    launcher = testing::FakeLauncher();
    launcher.add(steps_of(lines));
    EXPECT_EQ(run(), 1) << lines.back();
    ASSERT_EQ(writers.rows.size(), 2U) << lines.back();
    EXPECT_EQ(field(0, "failure"), "crash") << lines.back();
    EXPECT_NE(field(0, "message").find("the worker sent a broken message"), std::string::npos)
        << lines.back();
    EXPECT_EQ(launcher.records.at(0).terminated, 1);
  }
}

TEST_F(SupervisorTest, StopInputGivesNoRowsAndNoFurtherWorker) {
  options.mode = Mode::all;
  Script s = steps_of({hello_and_identity(kernel_part, "main", Mode::seq).front(),
                       msg(MessageTag::stop, {"input", "g.mtx:3: a broken line"})});
  s.status = ExitStatus{1, std::nullopt};
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(writers.rows.empty());
  EXPECT_EQ(launcher.records.size(), 1U);
  EXPECT_TRUE(printed("[FAIL] g.mtx:3: a broken line"));
}

TEST_F(SupervisorTest, StopEnvironmentGivesExitCodeThree) {
  options.mode = Mode::kokkos;
  Script s = steps_of({hello_and_identity(kernel_part, "main", Mode::kokkos).front(),
                       msg(MessageTag::stop, {"environment", "Kokkos did not start"})});
  s.status = ExitStatus{3, std::nullopt};
  launcher.add(s);
  EXPECT_EQ(run(), 3);
  EXPECT_TRUE(writers.rows.empty());
}

TEST_F(SupervisorTest, EndThenSignalIsAFailLineWithoutRows) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.status = ExitStatus{std::nullopt, 6};
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(0, "status"), "ok");
  EXPECT_TRUE(
      printed("[FAIL] the worker of 'main' (seq) ended with signal 6 (SIGABRT) after "
              "its last row"));
}

TEST_F(SupervisorTest, InterruptStopsTheCallWithoutRows) {
  options.mode = Mode::all;
  Script s = steps_of(hello_and_identity(kernel_part, "main", Mode::seq));
  s.steps.insert(s.steps.end() - 1, testing::interrupt());
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(writers.rows.empty());
  EXPECT_EQ(launcher.records.size(), 1U);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  EXPECT_TRUE(printed("[FAIL] interrupted"));
}

// A worker that hangs or sends one more line after end or stop (13.8): the
// rows of end stay, a stop keeps its message and its exit code.
TEST_F(SupervisorTest, HangAfterEndIsAFailLineAndKeepsTheRows) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.steps.back() = testing::deadline();
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(0, "status"), "ok");
  EXPECT_EQ(field(1, "status"), "ok");
  EXPECT_TRUE(
      printed("[FAIL] the worker of 'main' (seq) did not exit before the time limit after its "
              "last row"));
}

TEST_F(SupervisorTest, NoExitAfterEndIsAFailLine) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.exits = false;
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(0, "status"), "ok");
  EXPECT_TRUE(printed("did not exit before the time limit after its last row"));
}

TEST_F(SupervisorTest, LineAfterEndIsAFailLine) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.steps.insert(s.steps.end() - 1, line("garbage"));
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(0, "status"), "ok");
  EXPECT_TRUE(
      printed("[FAIL] the worker of 'main' (seq) sent a broken message after its last row"));
}

// The rows of all runs arrived, and then the worker failed before end
// (13.8: a crash or a deadline without end gives exit code 1). No row is
// missing, so one [FAIL] line carries the error.
TEST_F(SupervisorTest, BrokenLineAfterTheLastRowBeforeEndIsAFailLine) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.steps.insert(s.steps.end() - 2, line("garbage"));
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(1, "status"), "ok");
  EXPECT_TRUE(
      printed("[FAIL] the worker of 'main' (seq) sent a broken message after its last row, "
              "before its end message"));
}

TEST_F(SupervisorTest, SignalAfterTheLastRowBeforeEndIsAFailLine) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.steps.erase(s.steps.end() - 2);  // no end message
  s.status = ExitStatus{std::nullopt, 6};
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(1, "status"), "ok");
  EXPECT_TRUE(
      printed("[FAIL] the worker of 'main' (seq) ended with signal 6 (SIGABRT) after its last "
              "row, before its end message"));
}

TEST_F(SupervisorTest, ExitCodeZeroAfterTheLastRowWithoutEndIsAFailLine) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.steps.erase(s.steps.end() - 2);  // no end message
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_TRUE(
      printed("[FAIL] the worker of 'main' (seq) ended with exit code 0 after its last row, "
              "before its end message"));
}

TEST_F(SupervisorTest, DeadlineAfterTheLastRowBeforeEndIsAFailLine) {
  options.timeout_s = 600.0;
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.steps.erase(s.steps.end() - 2);  // no end message
  s.steps.back() = testing::deadline();
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(1, "status"), "ok");
  EXPECT_TRUE(
      printed("[FAIL] the worker of 'main' (seq) reached the time limit of 600 s after its last "
              "row, before its end message"));
}

TEST_F(SupervisorTest, HangAfterStopKeepsTheStop) {
  options.mode = Mode::all;
  Script s;
  s.steps = {line(hello_and_identity(kernel_part, "main", Mode::seq).front()),
             line(msg(MessageTag::stop, {"environment", "Kokkos did not start"})),
             testing::deadline()};
  launcher.add(s);
  EXPECT_EQ(run(), 3);
  EXPECT_TRUE(writers.rows.empty());
  EXPECT_EQ(launcher.records.size(), 1U);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  EXPECT_TRUE(printed("[FAIL] Kokkos did not start"));
}

TEST_F(SupervisorTest, NoExitAfterStopKeepsTheStop) {
  options.mode = Mode::all;
  Script s = steps_of({hello_and_identity(kernel_part, "main", Mode::seq).front(),
                       msg(MessageTag::stop, {"input", "g.mtx:3: a broken line"})});
  s.exits = false;
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(writers.rows.empty());
  EXPECT_EQ(launcher.records.size(), 1U);
  EXPECT_TRUE(printed("[FAIL] g.mtx:3: a broken line"));
}

TEST_F(SupervisorTest, LineAfterStopKeepsTheStop) {
  options.mode = Mode::all;
  const Script s =
      steps_of({hello_and_identity(kernel_part, "main", Mode::seq).front(),
                msg(MessageTag::stop, {"input", "g.mtx:3: a broken line"}), "garbage"});
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(writers.rows.empty());
  EXPECT_EQ(launcher.records.size(), 1U);
  EXPECT_TRUE(printed("[FAIL] g.mtx:3: a broken line"));
}

// A signal while no read_line runs (ADR-009, point 4): exit code 1 and the
// summary.
TEST_F(SupervisorTest, InterruptBeforeTheFirstWorkerStartsNoWorker) {
  launcher.interrupt_after = 0;
  launcher.add(passing(kernel_part, "main", Mode::seq, 2));
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(launcher.records.empty());
  EXPECT_TRUE(writers.rows.empty());
  EXPECT_TRUE(printed("[FAIL] interrupted"));
  EXPECT_FALSE(summary.str().empty());
}

TEST_F(SupervisorTest, InterruptBeforeSkipRowsWritesNone) {
  options.variants = {"seqonly"};
  options.mode = Mode::kokkos;
  launcher.interrupt_after = 0;
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(writers.rows.empty());
  EXPECT_TRUE(printed("[FAIL] interrupted"));
}

TEST_F(SupervisorTest, InterruptAfterTheLastWorkerKeepsItsRows) {
  launcher.interrupt_after = 1;
  launcher.add(passing(kernel_part, "main", Mode::seq, 2));
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(writers.rows.size(), 2U);
  EXPECT_TRUE(printed("[FAIL] interrupted"));
}

TEST_F(SupervisorTest, InterruptDuringTheWaitForTheExit) {
  launcher.interrupt_after = 1;
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.exits = false;
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  EXPECT_EQ(writers.rows.size(), 2U);
  EXPECT_TRUE(printed("[FAIL] interrupted"));
  EXPECT_FALSE(printed("time limit"));
}

// A worker that does not start: the rows so far stay, and the summary
// comes (rules/layer-0/terminal-output.md).
TEST_F(SupervisorTest, WorkerThatDoesNotStartGivesTheSummaryAndExitCodeThree) {
  options.mode = Mode::all;
  launcher.add(passing(kernel_part, "main", Mode::seq, 2));  // no script for the Kokkos form
  EXPECT_EQ(run(), 3);
  EXPECT_EQ(writers.rows.size(), 2U);
  EXPECT_TRUE(printed("[FAIL] no script left for a worker"));
  EXPECT_FALSE(summary.str().empty());
}

TEST_F(SupervisorTest, ForwardedWarningAppearsOnce) {
  options.mode = Mode::all;
  for (const Mode mode : {Mode::seq, Mode::kokkos}) {
    Script s = passing(kernel_part, "main", mode, 2);
    s.steps.insert(s.steps.begin() + 1,
                   line(msg(MessageTag::warn, {"g.mtx: 2 self-loops removed"})));
    launcher.add(s);
  }
  EXPECT_EQ(run(), 0);
  EXPECT_EQ(log.warnings().size(), 1U);
  std::size_t count = 0;
  const std::string text = err.str();
  for (auto at = text.find("self-loops"); at != std::string::npos;
       at = text.find("self-loops", at + 1)) {
    ++count;
  }
  EXPECT_EQ(count, 1U);
}

TEST_F(SupervisorTest, ForwardedFailMakesExitCodeOne) {
  Script s = passing(kernel_part, "main", Mode::seq, 2);
  s.steps.insert(s.steps.begin() + 2,
                 line(msg(MessageTag::fail, {"cannot write the result file a.txt: full"})));
  launcher.add(s);
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(writers.rows.size(), 2U);
}

TEST_F(SupervisorTest, FailedRowsAreSummarizedForEachCase) {
  options.repetitions = 3;
  launcher.add(passing(kernel_part, "main", Mode::seq, 6, "fail", "wrong_result", "K1.2: row 4"));
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(printed("[FAIL] spmv main seq plus-times/none: K1.2: row 4"));
  EXPECT_TRUE(printed("[FAIL] spmv main seq plus-times/random: K1.2: row 4"));
  EXPECT_TRUE(in_summary("[FAIL] spmv main seq plus-times/none: K1.2: row 4 (3 repetitions)"));
  EXPECT_TRUE(in_summary("Runs: 6 total, 0 passed, 6 failed, 0 skipped"));
}

TEST_F(SupervisorTest, AtMostTwentyFailedCasesAreShown) {
  options.variants.clear();
  Registry many;
  std::vector<std::string> names;
  names.reserve(11);
  for (int i = 0; i < 11; ++i) {
    names.push_back("v" + std::to_string(i));
  }
  for (const std::string& name : names) {
    many.add(VariantEntry{&kernel_part, name, seq_only, &no_driver});
    launcher.add(passing(kernel_part, name, Mode::seq, 2, "fail", "wrong_result", "bad"));
  }
  Supervisor supervisor(many, launcher, writers, files, clock, log, info, "/cases", summary);
  EXPECT_EQ(supervisor.run(options, "runner"), 1);
  std::size_t shown = 0;
  const std::string text = err.str();
  for (auto at = text.find("[INFO] repeat:"); at != std::string::npos;
       at = text.find("[INFO] repeat:", at + 1)) {
    ++shown;
  }
  EXPECT_EQ(shown, 20U);
  EXPECT_TRUE(printed("[INFO] more failed cases are in the CSV rows"));
  EXPECT_TRUE(in_summary("... and 2 more failed cases (see the CSV rows)"));
}

TEST_F(SupervisorTest, UsageErrorsGiveExitCodeTwoBeforeAnyWorker) {
  struct Case {
    const char* name;
    void (*change)(RunOptions&);
    const char* text;
  };
  const auto cases = std::to_array<Case>({
      {"unknown part", [](RunOptions& o) { o.part = "bfs"; },
       "unknown part 'bfs'; this program has the parts: spmv, fastsv"},
      {"part without variant", [](RunOptions& o) { o.part = "sv"; },
       "this program has no variant of the part 'sv'"},
      {"unknown variant", [](RunOptions& o) { o.variants = {"nope"}; },
       "the part 'spmv' has no variant 'nope'; this program has: main, seqonly"},
      {"graph needed",
       [](RunOptions& o) {
         o.part = "fastsv";
         o.graph.reset();
       },
       "give --graph or --generator"},
      {"param", [](RunOptions& o) { o.params = {{"k", "2"}}; }, "the part 'spmv' has no parameter"},
      {"case for one case",
       [](RunOptions& o) {
         o.part = "fastsv";
         o.case_key = "graph";
       },
       "--case does not apply to the part 'fastsv'"},
      {"unknown case", [](RunOptions& o) { o.case_key = "wide"; }, "wide"},
      {"result dir", [](RunOptions& o) { o.result_dir = "/no/such/folder"; },
       "--result-dir: the folder 'folder' does not exist"},
  });
  const RunOptions base = options;
  for (const Case& c : cases) {
    options = base;
    c.change(options);
    err.str("");
    EXPECT_EQ(run(), 2) << c.name;
    EXPECT_TRUE(printed(c.text)) << c.name << ": " << err.str();
    EXPECT_TRUE(printed("[INFO] run 'runner --help' for the options")) << c.name;
  }
  EXPECT_TRUE(launcher.records.empty());
  EXPECT_EQ(writers.opened, 0);
}

TEST_F(SupervisorTest, ResultDirThatExistsIsAccepted) {
  files.add_folder("/out");
  options.result_dir = "/out";
  launcher.add(passing(kernel_part, "main", Mode::seq, 2));
  EXPECT_EQ(run(), 0);
}

TEST_F(SupervisorTest, ResultDirThatIsAFileIsAUsageError) {
  files.add_file("/out", "text");
  options.result_dir = "/out";
  EXPECT_EQ(run(), 2);
  EXPECT_TRUE(launcher.records.empty());
}

TEST_F(SupervisorTest, ResultDirThatCannotBeCheckedIsAnIoError) {
  files.add_broken("/out");
  options.result_dir = "/out";
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(printed("[FAIL] out: cannot check the file"));
  EXPECT_TRUE(launcher.records.empty());
}

TEST_F(SupervisorTest, MissingBackendGivesExitCodeThree) {
  if (backend_compiled(Backend::cuda)) {
    GTEST_SKIP() << "the build has Cuda";
  }
  options.mode = Mode::kokkos;
  options.backend = Backend::cuda;
  EXPECT_EQ(run(), 3);
  EXPECT_TRUE(printed("the backend Cuda is not in this build"));
  EXPECT_TRUE(launcher.records.empty());
}

TEST_F(SupervisorTest, UnreadableSmallCaseIndexGivesExitCodeOne) {
  Registry broken;
  broken.add(VariantEntry{&testing::unreadable_part, "main", seq_only, &no_driver});
  options.graph.reset();
  Supervisor supervisor(broken, launcher, writers, files, clock, log, info, "/cases", summary);
  EXPECT_EQ(supervisor.run(options, "runner"), 1);
  EXPECT_TRUE(printed("the small cases are not in the place of the build"));
  EXPECT_EQ(writers.opened, 0);
}

TEST_F(SupervisorTest, RefusedCsvGivesExitCodeOneAndNoWorker) {
  writers.refuse = true;
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(launcher.records.empty());
}

TEST_F(SupervisorTest, FailedWriteStopsTheCall) {
  options.mode = Mode::all;
  writers.fail_after = 1;
  launcher.add(passing(kernel_part, "main", Mode::seq, 2));
  launcher.add(passing(kernel_part, "main", Mode::kokkos, 2));
  EXPECT_EQ(run(), 1);
  EXPECT_EQ(launcher.records.size(), 1U);
  EXPECT_EQ(launcher.records.at(0).terminated, 1);
  EXPECT_TRUE(printed("[FAIL] out.csv: cannot write a row"));
}

TEST_F(SupervisorTest, SmallCaseRowsNameTheirMatrix) {
  Registry small;
  small.add(VariantEntry{&kernel_part, "main", seq_only, &no_driver});
  options.graph.reset();
  options.mode = Mode::kokkos;  // not stated: skip rows only
  Supervisor supervisor(small, launcher, writers, files, clock, log, info, "/cases", summary);
  EXPECT_EQ(supervisor.run(options, "runner"), 0);
  ASSERT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(field(0, "graph"), "");
  EXPECT_EQ(field(0, "p_input"), "small");
  EXPECT_EQ(field(0, "status"), "skip");
}

TEST_F(SupervisorTest, ProblemPartRunsOneCase) {
  options.part = "fastsv";
  launcher.add(passing(problem_part, "main", Mode::seq, 1));
  EXPECT_EQ(run(), 0);
  ASSERT_EQ(writers.rows.size(), 1U);
  EXPECT_EQ(writers.columns.back(), "extra");
}

TEST_F(SupervisorTest, RepeatLineOfAOneCasePartHasNoCase) {
  options.part = "fastsv";
  launcher.add(passing(problem_part, "main", Mode::seq, 1, "fail", "wrong_result", "CC.2"));
  EXPECT_EQ(run(), 1);
  EXPECT_TRUE(
      printed("[INFO] repeat: runner --part fastsv --variant main --mode seq --graph "
              "g.mtx --repetitions 1 --seed 1\n"));
}

// ---- The plan of each form (15.3.5; DC9.1-2) ----

// --mode all: the form seq runs the four cases, the form kokkos the two
// masked cases, each plan with its own run indices from 0.
TEST_F(SupervisorTest, EachFormRunsItsOwnPlan) {
  registry.add(VariantEntry{&spgemm_part, "main", seq_and_kokkos, &no_driver});
  options.part = "spgemm";
  options.mode = Mode::all;
  launcher.add(passing(spgemm_part, "main", Mode::seq, 4));
  launcher.add(passing(spgemm_part, "main", Mode::kokkos, 2));
  EXPECT_EQ(run(), 0) << err.str();
  ASSERT_EQ(launcher.records.size(), 2U);
  ASSERT_EQ(writers.rows.size(), 6U);
  EXPECT_TRUE(printed("[INFO] spgemm main seq: 4 runs"));
  EXPECT_TRUE(printed(": 2 runs"));
  EXPECT_TRUE(has_arg(0, "--mode=seq"));
  EXPECT_TRUE(has_arg(1, "--mode=kokkos"));
  EXPECT_EQ(field(5, "status"), "ok");
  EXPECT_FALSE(printed("no selected case runs in this form"));
  EXPECT_TRUE(in_summary("Runs: 6 total, 6 passed, 0 failed, 0 skipped"));
  EXPECT_TRUE(in_summary("[OK] No warnings or errors"));
}

TEST_F(SupervisorTest, CaseWithoutARunInTheModeIsAUsageError) {
  registry.add(VariantEntry{&spgemm_part, "main", seq_and_kokkos, &no_driver});
  options.part = "spgemm";
  options.mode = Mode::kokkos;
  options.case_key = "plus-second";
  EXPECT_EQ(run(), 2);
  EXPECT_TRUE(printed("[FAIL] --case 'plus-second' selects no case with the form kokkos"))
      << err.str();
  EXPECT_TRUE(launcher.records.empty());
  EXPECT_EQ(writers.opened, 0);
}

// --mode all: a form without a selected case starts no worker, writes no
// row and prints one [INFO] line.
TEST_F(SupervisorTest, FormWithAnEmptyPlanStartsNoWorker) {
  registry.add(VariantEntry{&spgemm_part, "main", seq_and_kokkos, &no_driver});
  options.part = "spgemm";
  options.mode = Mode::all;
  options.case_key = "plus-second";
  launcher.add(passing(spgemm_part, "main", Mode::seq, 1));
  EXPECT_EQ(run(), 0) << err.str();
  ASSERT_EQ(launcher.records.size(), 1U);
  ASSERT_EQ(writers.rows.size(), 1U);
  EXPECT_TRUE(has_arg(0, "--mode=seq"));
  EXPECT_TRUE(printed("[INFO] spgemm main kokkos: no selected case runs in this form\n"));
  EXPECT_TRUE(in_summary("[OK] No warnings or errors"));
}

// A variant that does not state a form gets skip rows for the runs of the
// plan of that form only.
TEST_F(SupervisorTest, FormNotStatedGivesSkipRowsOfItsOwnPlan) {
  registry.add(VariantEntry{&spgemm_part, "seqonly", seq_only, &no_driver});
  options.part = "spgemm";
  options.variants = {"seqonly"};
  options.mode = Mode::all;
  launcher.add(passing(spgemm_part, "seqonly", Mode::seq, 4));
  EXPECT_EQ(run(), 0) << err.str();
  ASSERT_EQ(writers.rows.size(), 6U);
  EXPECT_EQ(field(4, "status"), "skip");
  EXPECT_EQ(field(4, "p_semiring"), "plus-times");
  EXPECT_EQ(field(5, "p_semiring"), "plus-pair");
  EXPECT_EQ(field(5, "p_mask"), "a");
  EXPECT_TRUE(in_summary("Runs: 6 total, 4 passed, 0 failed, 2 skipped"));
}

// K1 keeps one list of cases for both forms: --case with --mode kokkos runs.
TEST_F(SupervisorTest, KernelCasesRunInBothForms) {
  options.mode = Mode::kokkos;
  options.case_key = "plus-times/random";
  launcher.add(passing(kernel_part, "main", Mode::kokkos, 1));
  EXPECT_EQ(run(), 0) << err.str();
  ASSERT_EQ(writers.rows.size(), 1U);
  EXPECT_TRUE(has_arg(0, "--mode=kokkos"));
  EXPECT_TRUE(printed(": 1 runs"));
}

}  // namespace
}  // namespace sagmal
