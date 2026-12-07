// The variants of the program runner_fake_program (docs/architecture.md,
// 13.8 and 13.9). They register a fake kernel part under the name "spmv"
// with two fixed cases and no input file, and they calculate nothing
// (ADR-008, point 1). Each variant shows one behaviour of a worker: rows,
// a failed check, a signal, a hang, an exit, a print to stdout, an
// exception, a warning, a hang at the exit, a stop, a worker that ignores
// SIGTERM, and a check of the open descriptors.

#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/registry.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace {

using sagmal::PlannedCase;
using sagmal::PlannedRun;
using sagmal::RunOutcome;
using sagmal::WorkerContext;

constexpr std::array<std::string_view, 4> columns{"p_semiring", "p_mask", "p_input", "extra"};

std::vector<PlannedCase> fake_cases(const sagmal::RunOptions& options,
                                    const sagmal::InputOpener& /*files*/,
                                    const std::filesystem::path& /*cases_dir*/) {
  std::vector<PlannedCase> cases;
  for (const char* mask : {"none", "random"}) {
    cases.push_back(PlannedCase{std::string("plus-times/") + mask,
                                {std::string("plus-times"), std::string(mask),
                                 std::string(options.graph ? "graph" : "small")},
                                std::nullopt});
  }
  return sagmal::select_cases(std::move(cases), options.case_key);
}

const sagmal::PartInfo fake_part{"spmv", columns, true, &fake_cases};

template <class OneRun>
void run_all(WorkerContext& context, OneRun&& one_run) {
  const auto cases = context.part.cases(context.options, context.files, context.cases_dir);
  const auto plan = sagmal::plan_runs(cases, context.options.repetitions, context.row.mode);
  sagmal::run_plan(context, plan, one_run);
}

void ok(WorkerContext& context) {
  run_all(context, [](const PlannedRun& /*run*/) { return RunOutcome{}; });
}

void fails(WorkerContext& context) {
  run_all(context, [](const PlannedRun& /*run*/) {
    RunOutcome outcome;
    outcome.status = sagmal::Status::fail;
    outcome.failure = sagmal::Failure::wrong_result;
    outcome.message = "K1.2: row 0, expected 1, got 2";
    return outcome;
  });
}

void segv(WorkerContext& context) {
  run_all(context, [](const PlannedRun& run) {
    if (run.index == 1) {
      static_cast<void>(std::raise(SIGSEGV));
    }
    return RunOutcome{};
  });
}

// The environment variable with a file for the process id of a worker.
// The process tests then check that the worker ended.
constexpr const char* pid_file_variable = "SAGMAL_TEST_PID_FILE";

void write_pid() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): the worker has one thread here
  const char* file = std::getenv(pid_file_variable);
  if (file != nullptr) {
    std::ofstream out(file);
    out << ::getpid() << '\n';
  }
}

[[noreturn]] void sleep_for_ever() {
  while (true) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

void hang_at_exit() { sleep_for_ever(); }

void hangs(WorkerContext& context) {
  write_pid();
  run_all(context, [](const PlannedRun& /*run*/) {
    while (true) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return RunOutcome{};
  });
}

void exits(WorkerContext& context) {
  run_all(context, [](const PlannedRun& /*run*/) {
    std::exit(0);  // NOLINT(concurrency-mt-unsafe): a test of the crash rows
    return RunOutcome{};
  });
}

void prints(WorkerContext& context) {
  run_all(context, [](const PlannedRun& /*run*/) {
    std::cout << "noise from cout\n" << std::flush;
    std::printf("noise from printf\n");
    static_cast<void>(std::fflush(stdout));
    return RunOutcome{};
  });
}

void throws(WorkerContext& /*context*/) { throw std::logic_error("a framework bug"); }

void warns(WorkerContext& context) {
  context.log.warn("fake.mtx: 2 self-loops removed");
  ok(context);
}

// Passes each run and then hangs in an exit handler, after `end` (13.8).
void hangs_at_exit(WorkerContext& context) {
  static_cast<void>(std::atexit(hang_at_exit));
  ok(context);
}

// Stops with an input error before the first run and then hangs in an exit
// handler (13.8).
void stops_then_hangs(WorkerContext& /*context*/) {
  static_cast<void>(std::atexit(hang_at_exit));
  throw sagmal::InputError("g.mtx", "a broken file");
}

// Ignores SIGTERM and hangs, so only SIGKILL after the grace time ends it.
void ignores_term(WorkerContext& context) {
  static_cast<void>(std::signal(SIGTERM, SIG_IGN));
  write_pid();
  run_all(context, [](const PlannedRun& /*run*/) -> RunOutcome { sleep_for_ever(); });
}

// Fails a run if the worker holds a descriptor of the CSV file of --csv,
// which the supervisor keeps open (13.6: the worker gets only 0, 1, 2 and
// the channel of the supervisor).
void checks_fds(WorkerContext& context) {
  const std::optional<std::filesystem::path> csv = context.options.csv;
  run_all(context, [&csv](const PlannedRun& /*run*/) {
    RunOutcome outcome;
    struct stat file {};
    if (!csv.has_value() || ::stat(csv->c_str(), &file) != 0) {
      outcome.status = sagmal::Status::fail;
      outcome.failure = sagmal::Failure::wrong_result;
      outcome.message = "the worker has no --csv file to compare";
      return outcome;
    }
    std::vector<int> numbers;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
      numbers.push_back(std::stoi(entry.path().filename().string()));
    }
    for (const int fd : numbers) {  // the descriptor of the iterator is closed now
      struct stat open {};
      if (fd > 3 && ::fstat(fd, &open) == 0 && open.st_dev == file.st_dev &&
          open.st_ino == file.st_ino) {
        outcome.status = sagmal::Status::fail;
        outcome.failure = sagmal::Failure::wrong_result;
        outcome.message = "descriptor " + std::to_string(fd) + " is the --csv file";
      }
    }
    return outcome;
  });
}

void register_all() {
  using sagmal::Registration;
  using sagmal::VariantEntry;
  static const Registration r1{VariantEntry{&fake_part, "ok", sagmal::seq_and_kokkos, &ok}};
  static const Registration r2{VariantEntry{&fake_part, "fails", sagmal::seq_only, &fails}};
  static const Registration r3{VariantEntry{&fake_part, "segv", sagmal::seq_only, &segv}};
  static const Registration r4{VariantEntry{&fake_part, "hangs", sagmal::seq_only, &hangs}};
  static const Registration r5{VariantEntry{&fake_part, "exits", sagmal::seq_only, &exits}};
  static const Registration r6{VariantEntry{&fake_part, "prints", sagmal::seq_only, &prints}};
  static const Registration r7{VariantEntry{&fake_part, "throws", sagmal::seq_only, &throws}};
  static const Registration r8{VariantEntry{&fake_part, "warns", sagmal::seq_and_kokkos, &warns}};
  static const Registration r9{
      VariantEntry{&fake_part, "hangs-at-exit", sagmal::seq_only, &hangs_at_exit}};
  static const Registration r10{
      VariantEntry{&fake_part, "stops-then-hangs", sagmal::seq_only, &stops_then_hangs}};
  static const Registration r11{
      VariantEntry{&fake_part, "ignores-term", sagmal::seq_only, &ignores_term}};
  static const Registration r12{
      VariantEntry{&fake_part, "checks-fds", sagmal::seq_only, &checks_fds}};
}

[[maybe_unused]] const bool registered = (register_all(), true);

}  // namespace
