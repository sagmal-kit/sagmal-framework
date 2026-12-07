// The worker: one variant in one form (docs/architecture.md, 13.9; section
// 5; ADR-009, points 1 and 6).

#include "runner/worker.hpp"

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "runner/host.hpp"
#include "runner/sinks.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal {

namespace {

// The sink that the driver gets. It keeps the RowContext of the worker up
// to date when the driver sends the identity of its input, so make_row in
// run_plan gets the hash, the vertices and the entries (13.4, 13.7). If the
// driver sends no identity, it sends one before the first run: the graph
// columns of the options, the threads and the device of the session.
class TrackingSink final : public RunSink {
 public:
  TrackingSink(WorkerSink& sink, RowContext& row) : sink_(&sink), row_(&row) {}

  void identity(const InputIdentity& id, std::optional<int> threads,
                std::string_view device) override {
    row_->input = id.graph.name.empty() ? std::nullopt : std::optional<InputIdentity>(id);
    if (threads.has_value()) {
      row_->threads = threads;
    }
    if (!device.empty()) {
      row_->device = std::string(device);
    }
    send_identity();
  }
  void begin(std::size_t run) override {
    if (!identity_sent_) {
      send_identity();
    }
    begun_ = true;
    sink_->begin(run);
  }
  void row(std::size_t run, std::span<const CsvField> fields) override { sink_->row(run, fields); }
  void warning(std::string_view message) override { sink_->warning(message); }
  void error(std::string_view message) override { sink_->error(message); }
  void stop(StopKind kind, std::string_view message) override { sink_->stop(kind, message); }
  void end() override {
    if (!identity_sent_) {
      send_identity();
    }
    sink_->end();
  }

  [[nodiscard]] bool begun() const noexcept { return begun_; }

 private:
  void send_identity() {
    if (identity_sent_) {
      throw std::logic_error("the driver sent the identity two times");
    }
    identity_sent_ = true;
    sink_->identity(row_->input.value_or(InputIdentity{}), row_->threads, row_->device);
  }

  WorkerSink* sink_;
  RowContext* row_;
  bool identity_sent_ = false;
  bool begun_ = false;
};

}  // namespace

Worker::Worker(const Registry& registry, const GraphReader& graphs,
               const ReferenceDataReader& references, const InputOpener& files,
               ResultFiles& result_files, const Clock& clock, Log& log, WorkerSink& sink,
               const BuildInfo& build, std::filesystem::path cases_dir)
    : registry_(&registry),
      graphs_(&graphs),
      references_(&references),
      files_(&files),
      result_files_(&result_files),
      clock_(&clock),
      log_(&log),
      sink_(&sink),
      build_(&build),
      cases_dir_(std::move(cases_dir)) {}

int Worker::run(const RunOptions& options) {
  // Step 1 (13.9): the part, the variant and the form, then hello.
  const PartInfo* part = registry_->find_part(options.part);
  if (part == nullptr) {
    throw UsageError("this program has no variant of the part '" + text::ascii_only(options.part) +
                     "'");
  }
  const std::string& name = options.variants.at(0);
  const VariantEntry* entry = registry_->find_variant(options.part, name);
  if (entry == nullptr) {
    throw UsageError("the part '" + std::string(part->name) + "' has no variant '" +
                     text::ascii_only(name) + "' in this program");
  }
  if ((options.mode == Mode::seq && !has_seq(entry->forms)) ||
      (options.mode == Mode::kokkos && !has_kokkos(entry->forms))) {
    throw UsageError(form_not_supplied_message(options.mode));
  }
  const Backend backend =
      options.backend == Backend::automatic ? default_backend() : options.backend;
  sink_->hello(*part, entry->variant, options.mode, backend);

  RowContext row{*build_,
                 part->name,
                 entry->variant,
                 options.mode,
                 backend,
                 std::nullopt,
                 std::string{},
                 cpu_model(*files_),
                 planned_identity(options.graph),
                 options.seed};
  TrackingSink tracking(*sink_, row);
  std::optional<KokkosSession> session;
  try {
    // Step 3: Kokkos. The driver reads the input in step 2 (it knows the
    // request of its part), so Kokkos starts first here.
    if (options.mode == Mode::kokkos) {
      // DC8-1 of step 8: without --threads and OMP_NUM_THREADS, the threads
      // follow the CPU share of the container, for example 8 of 128 CPUs.
      const std::optional<int> share = cpu_share(*files_);
      const unsigned logical = std::thread::hardware_concurrency();
      // NOLINTNEXTLINE(concurrency-mt-unsafe): the worker has no other thread yet.
      const bool omp_set = std::getenv("OMP_NUM_THREADS") != nullptr;
      session.emplace(backend, start_threads(options.threads, omp_set, share, logical));
      const unsigned available = usable_cpus(logical, share);
      if (options.threads.has_value() && available > 0 &&
          *options.threads > static_cast<int>(available)) {
        log_->warn(text::format_int(*options.threads) + " threads requested, " +
                   text::format_int(available) + " available");
      }
      row.threads = session->threads();
      row.device = session->device();
    }
    // Steps 2 and 4: the driver reads the input, sends the identity and
    // runs the plan.
    WorkerContext context{options,        *part,      entry->variant, *graphs_, *references_,
                          *files_,        *clock_,    *log_,          tracking, row,
                          *result_files_, cases_dir_, session};
    entry->run(context);
  } catch (const EnvironmentError& error) {
    if (tracking.begun()) {
      throw;
    }
    sink_->stop(StopKind::environment, error.what());
    return 3;
  } catch (const InputError& error) {
    if (tracking.begun()) {
      throw;
    }
    sink_->stop(StopKind::input, error.what());
    return 1;
  } catch (const IoError& error) {
    if (tracking.begun()) {
      throw;
    }
    sink_->stop(StopKind::input, error.what());
    return 1;
  }
  // Step 5: end; the session stops at the end of the function.
  tracking.end();
  return 0;
}

}  // namespace sagmal
