// Integration tests of the runner as a process (docs/architecture.md, 13.6,
// 13.8 to 13.12): the program runner_fake_program with the fake variants of
// fake_part.cpp. The supervisor starts real workers through posix_spawn.

#include "support/process.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "sagmal/device/internal/session.hpp"
#include "support/temp_dir.hpp"

namespace {

using sagmal::testing::TempDir;
using Result = sagmal::testing::ProcessResult;

std::size_t count(std::string_view text, std::string_view part) {
  return sagmal::testing::count_text(text, part);
}

class ProcessTest : public ::testing::Test {
 protected:
  // Starts the program; stdout and stderr go to files of the test folder.
  pid_t start(const std::vector<std::string>& args) {
    return sagmal::testing::start_program(SAGMAL_FAKE_RUNNER, args, out_file(), err_file());
  }

  Result finish(pid_t pid) { return sagmal::testing::finish_program(pid, out_file(), err_file()); }

  Result run(const std::vector<std::string>& args) { return finish(start(args)); }

  [[nodiscard]] std::filesystem::path out_file() const { return dir.path() / "out.txt"; }
  [[nodiscard]] std::filesystem::path err_file() const { return dir.path() / "err.txt"; }

  TempDir dir;
};

TEST_F(ProcessTest, PassingVariantWritesTheCsvToStdout) {
  const Result r =
      run({"--part", "spmv", "--variant", "ok", "--mode", "seq", "--repetitions", "1"});
  EXPECT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(r.out.rfind("schema,", 0), 0U) << r.out;
  EXPECT_EQ(count(r.out, "\r\n"), 3U);   // header and two rows
  EXPECT_EQ(count(r.out, ",ok,,"), 2U);  // status ok, no failure
  EXPECT_NE(r.err.find("Runs: 2 total, 2 passed, 0 failed, 0 skipped"), std::string::npos);
}

TEST_F(ProcessTest, KokkosFormRecordsTheRealThreads) {
  const Result r = run({"--part", "spmv", "--variant", "ok", "--mode", "kokkos", "--backend",
                        "Serial", "--repetitions", "1", "--csv", (dir.path() / "s.csv").string()});
  EXPECT_EQ(r.code, 0) << r.err;
  const std::string csv = TempDir::read_file(dir.path() / "s.csv");
  EXPECT_EQ(count(csv, ",kokkos,Serial,1,"), 2U) << csv;
  if (sagmal::backend_compiled(sagmal::Backend::openmp)) {
    const Result o = run({"--part", "spmv", "--variant", "ok", "--mode", "kokkos", "--backend",
                          "OpenMP", "--threads", "2", "--repetitions", "1"});
    EXPECT_EQ(o.code, 0) << o.err;
    EXPECT_EQ(count(o.out, ",kokkos,OpenMP,2,"), 2U) << o.out;
  }
}

TEST_F(ProcessTest, FailedCheckGivesExitCodeOneAndTheRepeatLine) {
  const Result r = run({"--part", "spmv", "--variant", "fails", "--mode", "seq"});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, ",fail,wrong_result,"), 6U);
  EXPECT_NE(r.err.find("[INFO] repeat: runner_fake_program --part spmv --variant fails --mode seq "
                       "--case plus-times/none"),
            std::string::npos)
      << r.err;
}

TEST_F(ProcessTest, SignalGivesCrashRows) {
  const Result r =
      run({"--part", "spmv", "--variant", "segv", "--mode", "seq", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, ",ok,"), 1U) << r.out;
  EXPECT_EQ(count(r.out, ",fail,crash,"), 1U) << r.out;
}

TEST_F(ProcessTest, ExitWithoutEndIsACrash) {
  const Result r = run({"--part", "spmv", "--variant", "exits", "--mode", "seq"});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, ",fail,crash,"), 6U) << r.out;
  EXPECT_NE(r.out.find("the worker ended with exit code 0 before its end message"),
            std::string::npos);
}

TEST_F(ProcessTest, HangGivesTimeoutRows) {
  const auto start = std::chrono::steady_clock::now();
  const Result r = run({"--part", "spmv", "--variant", "hangs", "--mode", "seq", "--timeout", "1",
                        "--repetitions", "1"});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, ",fail,timeout,"), 2U) << r.out;
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(20));
}

TEST_F(ProcessTest, PrintOfAVariantDoesNotReachTheCsv) {
  const Result r = run({"--part", "spmv", "--variant", "prints", "--mode", "seq"});
  EXPECT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(r.out.find("noise"), std::string::npos);
  EXPECT_NE(r.err.find("noise from cout"), std::string::npos);
  EXPECT_NE(r.err.find("noise from printf"), std::string::npos);
}

TEST_F(ProcessTest, InternalErrorOfTheWorkerGivesCrashRows) {
  const Result r = run({"--part", "spmv", "--variant", "throws", "--mode", "seq"});
  EXPECT_EQ(r.code, 1);
  EXPECT_NE(r.err.find("[FAIL] internal error: a framework bug"), std::string::npos) << r.err;
  EXPECT_EQ(count(r.out, ",fail,crash,"), 6U);
  EXPECT_NE(r.out.find("while it read the input"), std::string::npos);
}

TEST_F(ProcessTest, WarningOfEachWorkerIsShownOnce) {
  // Two workers (seq and kokkos) send the same warning (13.10).
  const Result r = run({"--part", "spmv", "--variant", "warns", "--mode", "all", "--backend",
                        "Serial", "--repetitions", "1"});
  EXPECT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(count(r.err, "[WARN] fake.mtx: 2 self-loops removed"), 2U) << r.err;  // line, summary
}

TEST_F(ProcessTest, SkipRowsForAFormNotStated) {
  const Result r = run({"--part", "spmv", "--variant", "fails", "--mode", "kokkos"});
  EXPECT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(count(r.out, ",skip,"), 6U);
  EXPECT_NE(r.err.find("6 runs got skip"), std::string::npos);
}

TEST_F(ProcessTest, WrongCsvHeaderStopsTheCall) {
  const auto csv = dir.write_file("old.csv", "a,b\r\n1,2\r\n");
  const Result r = run({"--part", "spmv", "--variant", "ok", "--csv", csv.string()});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(r.err.find("[INFO] spmv ok"), std::string::npos);  // no worker
  EXPECT_EQ(TempDir::read_file(csv), "a,b\r\n1,2\r\n");
}

TEST_F(ProcessTest, InterruptStopsTheSupervisorAndItsWorker) {
  const auto start_time = std::chrono::steady_clock::now();
  const pid_t pid = start({"--part", "spmv", "--variant", "hangs", "--mode", "seq"});
  std::this_thread::sleep_for(std::chrono::milliseconds(800));
  ::kill(pid, SIGINT);
  const Result r = finish(pid);
  EXPECT_EQ(r.code, 1);
  EXPECT_NE(r.err.find("[FAIL] interrupted"), std::string::npos) << r.err;
  EXPECT_EQ(count(r.out, "\r\n"), 1U);  // the header only
  EXPECT_LT(std::chrono::steady_clock::now() - start_time, std::chrono::seconds(20));
}

TEST_F(ProcessTest, ListVersionAndHelp) {
  const Result list = run({"--list"});
  EXPECT_EQ(list.code, 0);
  EXPECT_NE(list.out.find("spmv ok seq_and_kokkos\n"), std::string::npos) << list.out;
  EXPECT_NE(list.out.find("spmv fails seq_only\n"), std::string::npos);
  const Result version = run({"--version"});
  EXPECT_EQ(version.code, 0);
  EXPECT_EQ(version.out.rfind("sagmal ", 0), 0U);
  EXPECT_NE(version.out.find("\nschema 1\n"), std::string::npos);
  const Result help = run({"--help"});
  EXPECT_EQ(help.code, 0);
  EXPECT_NE(help.out.find("spmv hangs seq_only"), std::string::npos);
}

TEST_F(ProcessTest, UsageErrorsGiveExitCodeTwo) {
  EXPECT_EQ(run({"--part", "bfs"}).code, 2);
  EXPECT_EQ(run({"--part", "spmv", "--param", "k=2"}).code, 2);
  EXPECT_EQ(run({"--part", "spmv", "--case", "wide"}).code, 2);
  EXPECT_EQ(run({"--nope"}).code, 2);
  const Result r = run({"--part", "spmv", "--result-dir", (dir.path() / "missing").string()});
  EXPECT_EQ(r.code, 2);
  EXPECT_EQ(r.err.find(dir.path().string()), std::string::npos);  // no path in a message
}

TEST_F(ProcessTest, DirectModeWritesRowsItself) {
  const Result r = run(
      {"--part", "spmv", "--variant", "fails", "--mode", "seq", "--worker", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, ",fail,wrong_result,"), 2U) << r.out;
  EXPECT_NE(r.err.find("Runs: 2 total, 0 passed, 2 failed, 0 skipped"), std::string::npos);
}

// The process id that a fake variant wrote into the file of
// SAGMAL_TEST_PID_FILE, or 0 before the variant wrote it.
pid_t read_pid(const std::filesystem::path& file) {
  std::ifstream in(file);
  long pid = 0;
  in >> pid;
  return static_cast<pid_t>(pid);
}

// Waits up to 10 s until the fake variant wrote its process id.
pid_t wait_for_pid(const std::filesystem::path& file) {
  for (int i = 0; i < 200; ++i) {
    const pid_t pid = read_pid(file);
    if (pid > 0) {
      return pid;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return 0;
}

// True if the process no longer runs: it is gone or a zombie that its new
// parent did not reap yet.
bool process_ended(pid_t pid) {
  std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
  if (!stat) {
    return true;
  }
  std::string text((std::istreambuf_iterator<char>(stat)), std::istreambuf_iterator<char>());
  const std::size_t close = text.rfind(')');
  return close != std::string::npos && close + 2 < text.size() && text[close + 2] == 'Z';
}

// Waits up to 10 s until the process ended.
bool waits_for_end(pid_t pid) {
  for (int i = 0; i < 200; ++i) {
    if (process_ended(pid)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return false;
}

// Sets SAGMAL_TEST_PID_FILE for the programs that this test starts.
class PidFile {
 public:
  explicit PidFile(std::filesystem::path file) : file_(std::move(file)) {
    ::setenv("SAGMAL_TEST_PID_FILE", file_.c_str(), 1);  // NOLINT(concurrency-mt-unsafe)
  }
  PidFile(const PidFile&) = delete;
  PidFile& operator=(const PidFile&) = delete;
  PidFile(PidFile&&) = delete;
  PidFile& operator=(PidFile&&) = delete;
  ~PidFile() { ::unsetenv("SAGMAL_TEST_PID_FILE"); }  // NOLINT(concurrency-mt-unsafe)
  [[nodiscard]] const std::filesystem::path& file() const noexcept { return file_; }

 private:
  std::filesystem::path file_;
};

TEST_F(ProcessTest, HangAtTheExitAfterEndKeepsTheRows) {
  const Result r = run({"--part", "spmv", "--variant", "hangs-at-exit", "--mode", "seq",
                        "--timeout", "2", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, ",0,ok,"), 2U) << r.out;
  EXPECT_EQ(count(r.out, "timeout"), 0U) << r.out;
  EXPECT_NE(r.err.find("[FAIL] the worker of 'hangs-at-exit' (seq) did not exit before the time "
                       "limit after its last row"),
            std::string::npos)
      << r.err;
}

TEST_F(ProcessTest, StopThenHangKeepsTheStop) {
  const Result r = run({"--part", "spmv", "--variant", "stops-then-hangs,ok", "--mode", "seq",
                        "--timeout", "2", "--repetitions", "1"});
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, "\r\n"), 1U) << r.out;  // the header only
  EXPECT_NE(r.err.find("[FAIL] g.mtx: a broken file"), std::string::npos) << r.err;
  EXPECT_EQ(r.err.find("[INFO] spmv ok"), std::string::npos) << r.err;  // no further worker
}

TEST_F(ProcessTest, TerminateEndsTheCallAndKeepsCompleteRows) {
  const PidFile pid_file(dir.path() / "worker.pid");
  const pid_t pid =
      start({"--part", "spmv", "--variant", "ok,hangs", "--mode", "seq", "--repetitions", "1"});
  const pid_t worker = wait_for_pid(pid_file.file());
  ASSERT_GT(worker, 0);
  ::kill(pid, SIGTERM);
  const Result r = finish(pid);
  EXPECT_EQ(r.code, 1);
  EXPECT_NE(r.err.find("[FAIL] interrupted"), std::string::npos) << r.err;
  EXPECT_EQ(count(r.out, ",0,ok,"), 2U) << r.out;
  EXPECT_EQ(count(r.out, "\r\n"), 3U) << r.out;  // the header and two complete rows
  EXPECT_TRUE(waits_for_end(worker));
}

TEST_F(ProcessTest, KilledSupervisorEndsItsWorker) {
  const PidFile pid_file(dir.path() / "worker.pid");
  const pid_t pid = start({"--part", "spmv", "--variant", "hangs", "--mode", "seq"});
  const pid_t worker = wait_for_pid(pid_file.file());
  ASSERT_GT(worker, 0);
  ::kill(pid, SIGKILL);
  static_cast<void>(finish(pid));
  EXPECT_TRUE(waits_for_end(worker));  // PR_SET_PDEATHSIG (13.8)
}

TEST_F(ProcessTest, WorkerThatIgnoresTerminateIsKilledAfterTheGrace) {
  const PidFile pid_file(dir.path() / "worker.pid");
  const auto start_time = std::chrono::steady_clock::now();
  const Result r = run({"--part", "spmv", "--variant", "ignores-term", "--mode", "seq", "--timeout",
                        "1", "--repetitions", "1"});
  const auto elapsed = std::chrono::steady_clock::now() - start_time;
  EXPECT_EQ(r.code, 1);
  EXPECT_EQ(count(r.out, ",fail,timeout,"), 2U) << r.out;
  EXPECT_GE(elapsed, std::chrono::milliseconds(2500));  // 1 s limit, then 2 s grace
  EXPECT_LT(elapsed, std::chrono::seconds(20));
  const pid_t worker = read_pid(pid_file.file());
  ASSERT_GT(worker, 0);
  EXPECT_TRUE(waits_for_end(worker));
}

TEST_F(ProcessTest, WorkerHasNoDescriptorOfTheSupervisor) {
  const auto csv = dir.path() / "rows.csv";
  const Result r = run({"--part", "spmv", "--variant", "checks-fds", "--mode", "seq",
                        "--repetitions", "1", "--csv", csv.string()});
  EXPECT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(count(TempDir::read_file(csv), ",0,ok,"), 2U) << TempDir::read_file(csv);
}

TEST_F(ProcessTest, CsvToDevStdoutReachesTheStandardOutput) {
  const Result r = run({"--part", "spmv", "--variant", "ok", "--mode", "seq", "--repetitions", "1",
                        "--csv", "/dev/stdout"});
  EXPECT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(count(r.out, ",0,ok,"), 2U) << r.out;
  EXPECT_EQ(count(r.err, ",0,ok,"), 0U) << r.err;
}

TEST_F(ProcessTest, DirectModeWithAWrongCsvHeaderIsAnInputError) {
  const auto csv = dir.write_file("old.csv", "a,b\r\n");
  const Result r = run(
      {"--part", "spmv", "--variant", "ok", "--mode", "seq", "--worker", "--csv", csv.string()});
  EXPECT_EQ(r.code, 1);
  EXPECT_NE(r.err.find("[FAIL] old.csv:1:"), std::string::npos) << r.err;
  EXPECT_EQ(r.err.find("internal error"), std::string::npos) << r.err;
}

// A signal while the supervisor writes only skip rows: no read_line runs
// (ADR-009, point 4). The FIFO blocks the open of the CSV output until the
// test opens it for reading, so the signal comes first. The test opens it
// without blocking and keeps it open until the supervisor ended, so a
// supervisor that ended early cannot block the test.
TEST_F(ProcessTest, InterruptDuringASkipOnlyCall) {
  const auto fifo = dir.path() / "rows.fifo";
  ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
  const pid_t pid =
      start({"--part", "spmv", "--variant", "fails", "--mode", "kokkos", "--csv", fifo.string()});
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  ::kill(pid, SIGINT);
  const int fd = ::open(fifo.c_str(), O_RDONLY | O_NONBLOCK);  // NOLINT: POSIX open
  ASSERT_GE(fd, 0);
  const Result r = finish(pid);
  std::string rows;
  std::array<char, 4096> buffer{};
  for (auto n = ::read(fd, buffer.data(), buffer.size()); n > 0;
       n = ::read(fd, buffer.data(), buffer.size())) {
    rows.append(buffer.data(), static_cast<std::size_t>(n));
  }
  ::close(fd);
  EXPECT_EQ(r.code, 1);
  EXPECT_NE(r.err.find("[FAIL] interrupted"), std::string::npos) << r.err;
  EXPECT_EQ(count(rows, ",skip,"), 0U) << rows;
}

TEST(DuplicateProgram, TwoVariantsOfOneNameStopBeforeTheOptions) {
  const TempDir dir;
  const Result r = sagmal::testing::run_program(SAGMAL_DUPLICATE_RUNNER, {"--list"}, dir.path());
  EXPECT_EQ(r.code, 1);
  EXPECT_NE(r.err.find("[FAIL] two variants of part 'spmv' have the name 'main'"),
            std::string::npos)
      << r.err;
  EXPECT_TRUE(r.out.empty()) << r.out;
}

}  // namespace
