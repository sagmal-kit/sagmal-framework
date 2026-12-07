// The supervisor (docs/architecture.md, 13.8; ADR-009, points 1 to 5;
// section 5).

#include "runner/supervisor.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "runner/channel.hpp"
#include "runner/host.hpp"
#include "runner/options_parser.hpp"
#include "runner/summary.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal {

namespace {

std::string join(const std::vector<std::string>& items) {
  std::string out;
  for (const std::string& item : items) {
    if (!out.empty()) {
      out += ", ";
    }
    out += item;
  }
  return out;
}

// How the work of one worker ended for the call.
enum class Next : std::uint8_t { next, stop_input, stop_environment, interrupted, write_failed };

// Why a worker ended without its end message (13.8, DC 14).
struct Cause {
  Failure failure;     // crash or timeout
  std::string act;     // "ended with signal 11 (SIGSEGV)": what the worker did
  std::string reason;  // "the worker " + act
  std::string in_run;  // the message of the run with begin and no row
  std::string later;   // "the worker ended": the later runs name only the place
};

Cause crash_cause(const ExitStatus& status) {
  if (status.signal.has_value()) {
    const std::string act = "ended with " + signal_text(*status.signal);
    const std::string reason = "the worker " + act;
    return Cause{Failure::crash, act, reason, reason + " in this run", "the worker ended"};
  }
  const std::string act = "ended with exit code " + text::format_int(status.code.value_or(0));
  const std::string reason = "the worker " + act;
  return Cause{Failure::crash, act, reason, reason + " before its end message", "the worker ended"};
}

Cause broken_cause() {
  const std::string act = "sent a broken message";
  const std::string reason = "the worker " + act;
  return Cause{Failure::crash, act, reason, reason + " in this run", "the worker ended"};
}

Cause timeout_cause(double timeout_s) {
  const std::string act =
      "reached the time limit of " + text::format_real_shortest(timeout_s) + " s";
  const std::string reason = "the worker " + act;
  return Cause{Failure::timeout, act, reason, reason + " in this run", reason};
}

std::optional<std::int64_t> parse_optional_int(std::string_view text) {
  if (text.empty()) {
    return std::nullopt;
  }
  const auto parsed = text::parse_int64(text);
  if (!parsed.ok() || parsed.value < 0) {
    throw std::invalid_argument("not a count");
  }
  return parsed.value;
}

// The fields of an identity message (13.6). std::invalid_argument for a
// broken field.
void apply_identity(const std::vector<std::string>& f, RowContext& row) {
  if (!f[0].empty()) {
    InputIdentity id;
    id.graph.name = f[0];
    if (f[1] == source_kind_name(SourceKind::file)) {
      id.graph.source = SourceKind::file;
    } else if (f[1] == source_kind_name(SourceKind::generator)) {
      id.graph.source = SourceKind::generator;
    } else {
      throw std::invalid_argument("graph_source");
    }
    id.graph.params = f[2];
    if (!f[3].empty()) {
      const auto hash = text::parse_hex16(f[3]);
      if (!hash.ok()) {
        throw std::invalid_argument("graph_hash");
      }
      id.graph.hash = hash.value;
    }
    if (const auto v = parse_optional_int(f[4])) {
      id.vertices = static_cast<index_t>(*v);
    }
    if (const auto e = parse_optional_int(f[5])) {
      id.entries = static_cast<offset_t>(*e);
    }
    row.input = id;
  } else if (!f[1].empty() || !f[2].empty() || !f[3].empty() || !f[4].empty() || !f[5].empty()) {
    throw std::invalid_argument("graph fields without a graph");
  }
  if (const auto t = parse_optional_int(f[6])) {
    row.threads = static_cast<int>(*t);
  }
  row.device = f[7];
}

// The verdict columns of a row message (13.6): status, failure and
// message. No status or failure: a broken row.
struct RowVerdictFields {
  std::optional<Status> status;
  std::optional<Failure> failure;
  std::string message;
};

RowVerdictFields verdict_fields(const std::vector<std::string>& names,
                                const std::vector<std::string>& f) {
  RowVerdictFields out;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (names[i] == "status") {
      out.status = status_from_name(f[i + 1]);
    } else if (names[i] == "failure") {
      out.failure = failure_from_name(f[i + 1]);
    } else if (names[i] == "message") {
      out.message = f[i + 1];
    }
  }
  return out;
}

// One worker: its messages, its rows and its end (13.6, 13.8).
class WorkerRun {
 public:
  WorkerRun(const PartInfo& part, std::string_view variant, Mode mode, const RunOptions& options,
            std::span<const PlannedRun> plan, RowContext& row, ResultWriter& writer,
            RunSummary& summary, Log& log, const ProcessLauncher& launcher)
      : launcher_(&launcher),
        part_(&part),
        variant_(variant),
        mode_(mode),
        options_(&options),
        plan_(plan),
        row_(&row),
        writer_(&writer),
        summary_(&summary),
        log_(&log),
        columns_(csv_columns(part).size()),
        has_row_(plan.size(), false),
        begun_(plan.size(), false) {}

  Next drive(WorkerProcess& process) {
    const auto timeout = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(options_->timeout_s));
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const auto grace = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(defaults::kill_grace_s));
    std::string line;
    while (true) {
      const auto event = process.read_line(line, deadline);
      if (event == WorkerProcess::Event::interrupted) {
        process.terminate(grace);
        log_->fail("interrupted");
        return Next::interrupted;
      }
      if (event == WorkerProcess::Event::deadline) {
        if (ended_ || stopped_.has_value()) {
          return after_last_message(process, grace, "did not exit before the time limit");
        }
        process.terminate(grace);
        return write_missing(timeout_cause(options_->timeout_s));
      }
      if (event == WorkerProcess::Event::end_of_channel) {
        return after_channel(process, deadline, grace);
      }
      const auto message = decode_message(line);
      bool ok = message.has_value();
      if (ok) {
        try {
          ok = handle(*message);
        } catch (const IoError& error) {  // the row did not reach the CSV output
          process.terminate(grace);
          log_->fail(error.what());
          return Next::write_failed;
        }
      }
      if (!ok) {
        if (ended_ || stopped_.has_value()) {
          return after_last_message(process, grace, "sent a broken message");
        }
        process.terminate(grace);
        return write_missing(broken_cause());
      }
    }
  }

 private:
  // The end of the worker after the end of its channel (13.8).
  Next after_channel(WorkerProcess& process, std::chrono::steady_clock::time_point deadline,
                     std::chrono::nanoseconds grace) {
    const ExitStatus status = process.wait(deadline);
    if (!status.code.has_value() && !status.signal.has_value()) {
      if (launcher_->interrupted()) {  // wait returns early on a signal
        process.terminate(grace);
        log_->fail("interrupted");
        return Next::interrupted;
      }
      if (ended_ || stopped_.has_value()) {
        return after_last_message(process, grace, "did not exit before the time limit");
      }
      process.terminate(grace);
      return write_missing(timeout_cause(options_->timeout_s));
    }
    if (stopped_.has_value()) {
      log_->fail(stop_message_);
      return stop_next();
    }
    if (ended_) {
      if (status.code == 0) {
        return Next::next;
      }
      const std::string how = status.signal.has_value()
                                  ? signal_text(*status.signal)
                                  : "exit code " + text::format_int(status.code.value_or(0));
      log_->fail(worker_text() + " ended with " + how + " after its last row");
      return Next::next;
    }
    return write_missing(crash_cause(status));
  }

  // The worker sent end or stop and then did not end in time, or sent one
  // more line (13.8). The rows of end stay, and no row is added; a stop
  // keeps its message and its kind.
  Next after_last_message(WorkerProcess& process, std::chrono::nanoseconds grace,
                          std::string_view what) {
    process.terminate(grace);
    if (stopped_.has_value()) {
      log_->fail(stop_message_);
      return stop_next();
    }
    log_->fail(worker_text() + " " + std::string(what) + " after its last row");
    return Next::next;
  }

  // "the worker of 'main' (seq)"
  [[nodiscard]] std::string worker_text() const {
    return "the worker of " + text::quoted(variant_) + " (" + std::string(mode_name(mode_)) + ")";
  }

  [[nodiscard]] Next stop_next() const {
    return stopped_ == StopKind::input ? Next::stop_input : Next::stop_environment;
  }

  // False for a message that does not fit the protocol (13.6).
  bool handle(const ChannelMessage& m) {
    if (ended_ || stopped_.has_value()) {
      return false;
    }
    if (!hello_) {
      return handle_hello(m);
    }
    switch (m.tag) {
      case MessageTag::hello:
        return false;
      case MessageTag::identity:
        return handle_identity(m.fields);
      case MessageTag::begin:
        return handle_begin(m.fields);
      case MessageTag::row:
        return handle_row(m.fields);
      case MessageTag::warn:
        log_->warn_once(m.fields[0]);
        return true;
      case MessageTag::fail:
        log_->fail_once(m.fields[0]);
        return true;
      case MessageTag::stop:
        return handle_stop(m.fields);
      case MessageTag::end:
        return handle_end();
    }
    return false;
  }

  // The first message must be hello, with the call of this worker.
  bool handle_hello(const ChannelMessage& m) {
    if (m.tag != MessageTag::hello) {
      return false;
    }
    hello_ = true;
    const auto& f = m.fields;
    const bool backend_ok = mode_ == Mode::seq || f[4] == backend_name(options_->backend);
    return f[0] == text::format_int(channel_protocol_version) && f[1] == part_->name &&
           f[2] == variant_ && f[3] == mode_name(mode_) && backend_ok;
  }

  bool handle_identity(const std::vector<std::string>& f) {
    if (identity_ || any_begun_) {
      return false;
    }
    identity_ = true;
    try {
      apply_identity(f, *row_);
    } catch (const std::invalid_argument&) {
      return false;
    }
    return true;
  }

  bool handle_begin(const std::vector<std::string>& f) {
    const auto index = run_index(f[0]);
    if (!index.has_value() || current_.has_value() || begun_[*index]) {
      return false;
    }
    begun_[*index] = true;
    any_begun_ = true;
    current_ = index;
    return true;
  }

  bool handle_stop(const std::vector<std::string>& f) {
    if (any_begun_) {
      return false;
    }
    if (f[0] == stop_kind_name(StopKind::input)) {
      stopped_ = StopKind::input;
    } else if (f[0] == stop_kind_name(StopKind::environment)) {
      stopped_ = StopKind::environment;
    } else {
      return false;
    }
    stop_message_ = f[1];
    return true;
  }

  // end comes after the last row, outside a run.
  bool handle_end() {
    if (current_.has_value()) {
      return false;
    }
    if (std::find(has_row_.begin(), has_row_.end(), false) != has_row_.end()) {
      return false;
    }
    ended_ = true;
    return true;
  }

  [[nodiscard]] std::optional<std::size_t> run_index(std::string_view text) const {
    const auto parsed = text::parse_uint64(text);
    if (!parsed.ok() || parsed.value >= plan_.size()) {
      return std::nullopt;
    }
    return static_cast<std::size_t>(parsed.value);
  }

  bool handle_row(const std::vector<std::string>& f) {
    const auto index = run_index(f[0]);
    if (!index.has_value() || current_ != index || f.size() != columns_ + 1) {
      return false;
    }
    std::vector<CsvField> fields;
    fields.reserve(columns_);
    for (std::size_t i = 1; i < f.size(); ++i) {
      fields.push_back(csv_field_of(f[i]));
    }
    const RowVerdictFields verdict = verdict_fields(csv_columns(*part_), f);
    if (!verdict.status.has_value() || !verdict.failure.has_value()) {
      return false;
    }
    const Status status = *verdict.status;
    const Failure failure = *verdict.failure;
    writer_->write_row(fields);
    has_row_[*index] = true;
    current_.reset();
    last_done_ = index;
    summary_->add(RowVerdict{variant_, mode_, options_->backend, plan_[*index].the_case, status,
                             failure, verdict.message});
    return true;
  }

  // The rows of the runs without a row (13.8, DC 14). If the rows of all
  // runs arrived before the worker failed, no row is missing, and one
  // [FAIL] line carries the error (exit code 1, 13.8).
  Next write_missing(const Cause& cause) {
    if (std::find(has_row_.begin(), has_row_.end(), false) == has_row_.end()) {
      log_->fail(worker_text() + " " + cause.act + " after its last row, before its end message");
      return Next::next;
    }
    const std::optional<std::size_t> where = current_.has_value() ? current_ : last_done_;
    std::string later;
    if (where.has_value()) {
      const PlannedRun& run = plan_[*where];
      later = "not run: " + cause.later + (current_.has_value() ? " in case " : " after case ") +
              run.the_case->key + ", repetition " + text::format_int(run.repetition);
    }
    for (std::size_t i = 0; i < plan_.size(); ++i) {
      if (has_row_[i]) {
        continue;
      }
      RunOutcome outcome;
      outcome.status = Status::fail;
      outcome.failure = cause.failure;
      if (current_ == i) {
        outcome.message = cause.in_run;
      } else if (!any_begun_) {
        outcome.message = "not run: " + cause.reason + " while it read the input";
      } else {
        outcome.message = later;
      }
      const auto fields = make_row(*row_, *part_, &plan_[i], outcome);
      try {
        writer_->write_row(fields);
      } catch (const IoError& error) {
        log_->fail(error.what());
        return Next::write_failed;
      }
      has_row_[i] = true;
      summary_->add(RowVerdict{variant_, mode_, options_->backend, plan_[i].the_case,
                               outcome.status, outcome.failure, outcome.message});
    }
    return Next::next;
  }

  const ProcessLauncher* launcher_;
  const PartInfo* part_;
  std::string_view variant_;
  Mode mode_;
  const RunOptions* options_;
  std::span<const PlannedRun> plan_;
  RowContext* row_;
  ResultWriter* writer_;
  RunSummary* summary_;
  Log* log_;
  std::size_t columns_;
  std::vector<bool> has_row_;
  std::vector<bool> begun_;
  std::optional<std::size_t> current_;
  std::optional<std::size_t> last_done_;
  bool hello_ = false;
  bool identity_ = false;
  bool any_begun_ = false;
  bool ended_ = false;
  std::optional<StopKind> stopped_;
  std::string stop_message_;
};

// Step 1 (13.8): the part of the call.
const PartInfo& select_part(const Registry& registry, const std::string& name) {
  if (!is_part_name(name)) {
    std::vector<std::string> program_parts;
    for (const VariantEntry& entry : registry.entries()) {
      const std::string part(entry.part->name);
      if (std::find(program_parts.begin(), program_parts.end(), part) == program_parts.end()) {
        program_parts.push_back(part);
      }
    }
    throw UsageError("unknown part " + text::quoted(name) + "; this program has the parts: " +
                     (program_parts.empty() ? std::string("none") : join(program_parts)));
  }
  const PartInfo* part = registry.find_part(name);
  if (part == nullptr) {
    throw UsageError("this program has no variant of the part " + text::quoted(name));
  }
  return *part;
}

// Step 1 (13.8): the variants of the call; all variants of the part
// without --variant.
std::vector<const VariantEntry*> select_variants(const Registry& registry, const PartInfo& part,
                                                 const std::vector<std::string>& wanted) {
  if (wanted.empty()) {
    return registry.variants_of(part.name);
  }
  const std::vector<const VariantEntry*> all = registry.variants_of(part.name);
  std::vector<const VariantEntry*> variants;
  variants.reserve(wanted.size());
  for (const std::string& name : wanted) {
    const VariantEntry* entry = registry.find_variant(part.name, name);
    if (entry == nullptr) {
      std::vector<std::string> names;
      names.reserve(all.size());
      for (const VariantEntry* e : all) {
        names.emplace_back(e->variant);
      }
      throw UsageError("the part " + text::quoted(part.name) + " has no variant " +
                       text::quoted(name) + "; this program has: " + join(names));
    }
    variants.push_back(entry);
  }
  return variants;
}

// Step 2 (13.22, design of the options): the options against the part, and
// the backend of the Kokkos form.
RunOptions checked_options(const PartInfo& part, const RunOptions& given,
                           const InputOpener& files) {
  if (!part.small_cases && !given.graph.has_value()) {
    throw UsageError("give --graph or --generator");
  }
  if (!given.params.empty()) {
    throw UsageError("the part " + text::quoted(part.name) + " has no parameter; remove --param");
  }
  // An error of the file system other than "not found" is an IoError
  // (exit code 1), not a usage error.
  if (given.result_dir.has_value() && !files.is_folder(*given.result_dir)) {
    throw UsageError("--result-dir: the folder " + text::quoted(display_name(*given.result_dir)) +
                     " does not exist");
  }
  RunOptions options = given;
  if (options.mode != Mode::seq) {
    if (options.backend == Backend::automatic) {
      options.backend = default_backend();
    } else if (!backend_compiled(options.backend)) {
      throw_backend_missing(options.backend);
    }
  }
  return options;
}

// The forms of the call, in the order seq, kokkos.
std::vector<Mode> forms_of(Mode mode) {
  std::vector<Mode> forms;
  if (mode != Mode::kokkos) {
    forms.push_back(Mode::seq);
  }
  if (mode != Mode::seq) {
    forms.push_back(Mode::kokkos);
  }
  return forms;
}

// The progress line before a worker (13.10).
std::string progress_line(const PartInfo& part, const VariantEntry& entry, Mode form,
                          const RunOptions& options, std::size_t runs) {
  std::string progress = std::string(part.name) + " " + std::string(entry.variant) + " " +
                         std::string(mode_name(form));
  if (form == Mode::kokkos) {
    progress += " " + std::string(backend_name(options.backend));
    if (options.threads.has_value()) {
      progress += " " + text::format_int(*options.threads) + " threads";
    }
  }
  progress += ": " + text::format_int(static_cast<std::int64_t>(runs)) + " runs";
  return progress;
}

// The arguments of the worker of one variant and form.
std::vector<std::string> worker_arguments(const RunOptions& options, const VariantEntry& entry,
                                          Mode form) {
  RunOptions worker = options;
  worker.variants = {std::string(entry.variant)};
  worker.mode = form;
  worker.worker = true;
  worker.channel = limits::min_channel_fd;
  return runner::to_arguments(worker);
}

// The skip rows of a form that the variant does not state (10.9).
// Next::write_failed if a row did not reach the CSV output.
Next write_skip_rows(const RowContext& row, const PartInfo& part, const VariantEntry& entry,
                     Mode form, const RunOptions& options, std::span<const PlannedRun> plan,
                     ResultWriter& writer, RunSummary& summary, Log& log) {
  RunOutcome outcome;
  outcome.status = Status::skip;
  outcome.message = form_not_supplied_message(form);
  try {
    for (const PlannedRun& run : plan) {
      writer.write_row(make_row(row, part, &run, outcome));
      summary.add(RowVerdict{entry.variant, form, options.backend, run.the_case, outcome.status,
                             outcome.failure, outcome.message});
    }
  } catch (const IoError& error) {
    log.fail(error.what());
    return Next::write_failed;
  }
  return Next::next;
}

// The plan of each form of the call (13.3; architecture 15.3.5, DC9.1-2).
struct FormPlans {
  std::vector<PlannedRun> seq;
  std::vector<PlannedRun> kokkos;

  [[nodiscard]] std::span<const PlannedRun> of(Mode form) const noexcept {
    return form == Mode::seq ? std::span<const PlannedRun>(seq)
                             : std::span<const PlannedRun>(kokkos);
  }
};

// Step 3 (13.8): one plan for each form of the call. With --mode seq or
// --mode kokkos, a --case that selects cases, but none of this form, is a
// usage error (15.3.5).
FormPlans plans_of(std::span<const PlannedCase> cases, const RunOptions& options) {
  FormPlans plans;
  for (const Mode form : forms_of(options.mode)) {
    (form == Mode::seq ? plans.seq : plans.kokkos) = plan_runs(cases, options.repetitions, form);
  }
  if (options.mode != Mode::all && options.case_key.has_value() && !cases.empty() &&
      plans.of(options.mode).empty()) {
    throw UsageError("--case '" + text::ascii_only(*options.case_key) +
                     "' selects no case with the form " + std::string(mode_name(options.mode)));
  }
  return plans;
}

// The line of a form whose plan is empty: it starts no worker and writes no
// row (13.8, step 5; DC9.1-2).
std::string empty_plan_line(const PartInfo& part, const VariantEntry& entry, Mode form) {
  return std::string(part.name) + " " + std::string(entry.variant) + " " +
         std::string(mode_name(form)) + ": no selected case runs in this form";
}

// What the forms of one call share (13.8, step 5).
struct CallContext {
  const BuildInfo& build;
  const PartInfo& part;
  const RunOptions& options;
  const FormPlans& plans;
  const std::string& cpu;
  ProcessLauncher& launcher;
  ResultWriter& writer;
  RunSummary& summary;
  Log& log;
};

// One variant in one form (13.8, step 5): skip rows for a form that the
// variant does not state, else one worker.
Next run_form(const CallContext& call, const VariantEntry& entry, Mode form) {
  // A signal between two workers, while no read_line runs (ADR-009,
  // point 4).
  if (call.launcher.interrupted()) {
    call.log.fail("interrupted");
    return Next::interrupted;
  }
  const RunOptions& options = call.options;
  const std::span<const PlannedRun> plan = call.plans.of(form);
  if (plan.empty()) {
    call.log.info(empty_plan_line(call.part, entry, form));
    return Next::next;
  }
  RowContext row{call.build,
                 call.part.name,
                 entry.variant,
                 form,
                 options.backend == Backend::automatic ? default_backend() : options.backend,
                 std::nullopt,
                 std::string{},
                 call.cpu,
                 planned_identity(options.graph),
                 options.seed};
  const bool stated = form == Mode::seq ? has_seq(entry.forms) : has_kokkos(entry.forms);
  if (!stated) {
    return write_skip_rows(row, call.part, entry, form, options, plan, call.writer, call.summary,
                           call.log);
  }
  call.log.info(progress_line(call.part, entry, form, options, plan.size()));
  std::unique_ptr<WorkerProcess> process;
  try {
    process = call.launcher.start(worker_arguments(options, entry, form));
  } catch (const EnvironmentError& error) {  // as stop environment: summary, exit code 3
    call.log.fail(error.what());
    return Next::stop_environment;
  }
  WorkerRun one(call.part, entry.variant, form, options, plan, row, call.writer, call.summary,
                call.log, call.launcher);
  return one.drive(*process);
}

}  // namespace

Supervisor::Supervisor(const Registry& registry, ProcessLauncher& launcher,
                       ResultWriterFactory& writers, const InputOpener& files, const Clock& clock,
                       Log& log, const BuildInfo& build, std::filesystem::path cases_dir,
                       std::ostream& err)
    : registry_(&registry),
      launcher_(&launcher),
      writers_(&writers),
      files_(&files),
      clock_(&clock),
      log_(&log),
      build_(&build),
      cases_dir_(std::move(cases_dir)),
      err_(&err) {}

int Supervisor::run(const RunOptions& options, std::string_view program) {
  try {
    return run_checked(options, program);
  } catch (const UsageError& error) {
    log_->fail(error.what());
    log_->info("run '" + display_name(std::filesystem::path(program)) + " --help' for the options");
    return 2;
  } catch (const EnvironmentError& error) {
    log_->fail(error.what());
    return 3;
  } catch (const Error& error) {  // InputError, IoError: steps 3 and 4 (13.8)
    log_->fail(error.what());
    return 1;
  }
}

int Supervisor::run_checked(const RunOptions& given, std::string_view program) {
  const auto start = clock_->now();
  // Step 1: the part and the variants.
  const PartInfo& part = select_part(*registry_, given.part);
  const std::vector<const VariantEntry*> variants =
      select_variants(*registry_, part, given.variants);

  // Step 2: the options against the part (13.22, design of the options).
  const RunOptions options = checked_options(part, given, *files_);

  // Step 3: the plan (13.3).
  RunOptions without_case = options;
  without_case.case_key.reset();
  const std::vector<PlannedCase> every_case = part.cases(without_case, *files_, cases_dir_);
  if (options.case_key.has_value() && every_case.size() == 1) {
    throw UsageError("--case does not apply to the part " + text::quoted(part.name) +
                     ", whose plan has one case");
  }
  const std::vector<PlannedCase> cases =
      options.case_key.has_value() ? part.cases(options, *files_, cases_dir_) : every_case;
  const FormPlans plans = plans_of(cases, options);

  // Step 4: the CSV output.
  const std::unique_ptr<ResultWriter> writer = writers_->open(options.csv, csv_columns(part));

  // Step 5: each variant and each form.
  RunSummary summary(*log_, options, std::string(program), every_case.size() > 1);
  const std::string cpu = cpu_model(*files_);
  const CallContext call{*build_, part, options, plans, cpu, *launcher_, *writer, summary, *log_};
  Next next = Next::next;
  for (const VariantEntry* entry : variants) {
    for (const Mode form : forms_of(options.mode)) {
      next = run_form(call, *entry, form);
      if (next != Next::next) {
        break;
      }
    }
    if (next != Next::next) {
      break;
    }
  }

  // A signal after the last worker or during the skip rows.
  if (next == Next::next && launcher_->interrupted()) {
    log_->fail("interrupted");
    next = Next::interrupted;
  }

  // Step 6: the summary (13.10).
  summary.print(*err_, clock_->now() - start);
  if (next == Next::stop_environment) {
    return 3;
  }
  return log_->exit_code();
}

}  // namespace sagmal
