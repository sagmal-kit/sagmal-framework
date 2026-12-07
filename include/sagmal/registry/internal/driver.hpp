// The driver loop and the sink of a worker (docs/architecture.md, 13.4). The
// typed driver of an interface (run_spmv<K>, run_cc<A>) makes the inputs of
// one run and calls run_plan. No Kokkos: the session is only declared here.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/core/internal/timing.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal {

class KokkosSession;  // device/internal/session.hpp (13.1)

class RunSink {  // where a worker puts its results
 public:
  virtual ~RunSink() = default;
  virtual void identity(const InputIdentity& id, std::optional<int> threads,
                        std::string_view device) = 0;  // after the read and the Kokkos start
  virtual void begin(std::size_t run) = 0;             // before the call of run k
  virtual void row(std::size_t run, std::span<const CsvField> fields) = 0;
  virtual void warning(std::string_view message) = 0;  // 13.10
  virtual void error(std::string_view message) = 0;
  virtual void stop(StopKind kind, std::string_view message) = 0;  // input or environment
  virtual void end() = 0;
};

struct WorkerContext {  // what a driver gets; all references are injected
  const RunOptions& options;
  const PartInfo& part;
  std::string_view variant;
  const GraphReader& graphs;
  const ReferenceDataReader& references;
  const InputOpener& files;
  const Clock& clock;
  Log& log;
  RunSink& sink;
  const RowContext& row;
  ResultFiles& result_files;               // the adapter of the full-result files (13.23)
  const std::filesystem::path& cases_dir;  // the small-case folder (13.20)
  std::optional<KokkosSession>& session;   // empty for seq
};

// The framework phases of one run (docs/architecture.md, 13.4): "inputs", "transfer",
// "check".
enum class Phase : std::uint8_t { inputs, transfer, check };

[[nodiscard]] std::string_view phase_name(Phase phase) noexcept;

// Runs framework code of one phase. A std::exception gives the outcome
// fail, exception, "<phase> stopped: <what>" and the result false (13.4).
template <class F>
[[nodiscard]] bool run_phase(RunOutcome& outcome, Phase phase, F&& f) {
  try {
    std::forward<F>(f)();
    return true;
  } catch (const std::exception& error) {
    outcome.status = Status::fail;
    outcome.failure = Failure::exception;
    outcome.message = std::string(phase_name(phase)) + " stopped: " + error.what();
    return false;
  }
}

// The message of an exception of a variant that is not a std::exception.
inline constexpr std::string_view foreign_exception_message =
    "the variant threw an exception that is not a std::exception";

// Calls the variant. An exception gives the outcome fail, exception and the
// text of what(), or foreign_exception_message, and the result false (13.4;
// rules/layer-0/resilience.md, rule 1.2: one unit of work).
template <class F>
[[nodiscard]] bool call_variant(RunOutcome& outcome, F&& f) {
  try {
    std::forward<F>(f)();
    return true;
  } catch (const std::exception& error) {
    outcome.status = Status::fail;
    outcome.failure = Failure::exception;
    outcome.message = error.what();
    return false;
  } catch (...) {  // NOLINT(bugprone-empty-catch): the outcome records the failure
    outcome.status = Status::fail;
    outcome.failure = Failure::exception;
    outcome.message = std::string(foreign_exception_message);
    return false;
  }
}

// Calls the variant inside the timer scope of the run (13.4, step 2):
// returned = call_variant(outcome, call), and time_s from the clock readings
// just before and after the call if the variant returned. The one timer
// helper of the typed drivers.
template <class F>
void timed_call(const WorkerContext& context, KernelRecord& record, RunOutcome& outcome,
                bool& returned, F&& call) {
  std::chrono::nanoseconds start{0};
  std::chrono::nanoseconds stop{0};
  {
    const TimingScope scope(context.clock, record);
    start = context.clock.now();
    returned = call_variant(outcome, std::forward<F>(call));
    stop = context.clock.now();
  }
  if (returned) {
    outcome.time_s = seconds(stop - start);
  }
}

// Calls f.template operator()<T>() with the type T at `index` of the tuple
// type Tuple (architecture 15.1.3). A typed driver calls the semiring of a
// case this way. std::logic_error for an index outside the tuple.
template <class Tuple, class F>
void for_type_at(std::size_t index, F&& f) {
  constexpr std::size_t size = std::tuple_size_v<Tuple>;
  if (index >= size) {
    throw std::logic_error("for_type_at: index " + std::to_string(index) + " of a tuple of " +
                           std::to_string(size) + " types");
  }
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    static_cast<void>(
        ((index == I && (f.template operator()<std::tuple_element_t<I, Tuple>>(), true)) || ...));
  }(std::make_index_sequence<size>{});
}

// For each run of the plan: sink.begin(k); one_run(run); make_row;
// sink.row(k, ...) (13.4). OneRun: RunOutcome(const PlannedRun&). The typed
// driver handles the errors inside a run with run_phase and call_variant;
// an exception that leaves one_run ends the worker.
template <class OneRun>
void run_plan(WorkerContext& context, std::span<const PlannedRun> plan, OneRun&& one_run) {
  for (const PlannedRun& run : plan) {
    context.sink.begin(run.index);
    const RunOutcome outcome = one_run(run);
    const auto fields = make_row(context.row, context.part, &run, outcome);
    context.sink.row(run.index, fields);
  }
}

}  // namespace sagmal
