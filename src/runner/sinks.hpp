// The sinks of a worker (docs/architecture.md, 13.4 and 13.6): the channel
// to the supervisor, and the direct mode that writes the rows itself
// (ADR-009, point 6).

#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "runner/channel.hpp"
#include "runner/summary.hpp"
#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"

namespace sagmal {

class ResultWriterFactory {  // adapter for the CSV output; tests use a fake (13.8)
 public:
  virtual ~ResultWriterFactory() = default;
  // --csv <file>: a CsvFileWriter; else a CsvStreamWriter on the kept stdout.
  [[nodiscard]] virtual std::unique_ptr<ResultWriter> open(
      const std::optional<std::filesystem::path>& csv, std::vector<std::string> columns) = 0;
};

// The factory of the runner program: --csv opens a CsvFileWriter, else a
// True for /dev/stdout, /dev/fd/1 and /proc/self/fd/1: --csv with such a
// name writes to the kept stdout, as a call without --csv (13.8).
[[nodiscard]] bool names_standard_output(const std::filesystem::path& csv);

// CsvStreamWriter on the stream of the kept stdout (13.8).
class StandardResultWriterFactory final : public ResultWriterFactory {
 public:
  explicit StandardResultWriterFactory(std::ostream& stdout_stream);
  [[nodiscard]] std::unique_ptr<ResultWriter> open(const std::optional<std::filesystem::path>& csv,
                                                   std::vector<std::string> columns) override;

 private:
  std::ostream* stdout_;
};

// The sink of the worker: RunSink and the hello message (13.6, 13.9).
class WorkerSink : public RunSink {
 public:
  virtual void hello(const PartInfo& part, std::string_view variant, Mode mode,
                     Backend backend) = 0;
};

// A write to the channel failed. The worker ends with exit code 1 (13.6).
class ChannelWriteError : public std::runtime_error {
 public:
  ChannelWriteError();
};

// The channel mode: each call is one message of 13.6.
class ChannelSink final : public WorkerSink {
 public:
  // Writes one whole message; false if the write failed.
  using Write = std::function<bool(std::string_view)>;
  explicit ChannelSink(Write write);

  void hello(const PartInfo& part, std::string_view variant, Mode mode, Backend backend) override;
  // An empty id.graph.name gives six empty graph fields: a call without a
  // graph (13.6).
  void identity(const InputIdentity& id, std::optional<int> threads,
                std::string_view device) override;
  void begin(std::size_t run) override;
  void row(std::size_t run, std::span<const CsvField> fields) override;
  void warning(std::string_view message) override;
  void error(std::string_view message) override;
  void stop(StopKind kind, std::string_view message) override;
  void end() override;

 private:
  void send(MessageTag tag, std::span<const std::string> fields);

  Write write_;
};

// The direct mode (13.6; ADR-009, point 6): --worker without --channel. The
// worker writes the rows itself and prints the summary.
class DirectSink final : public WorkerSink {
 public:
  DirectSink(ResultWriterFactory& writers, const RunOptions& options, const InputOpener& files,
             std::filesystem::path cases_dir, Log& log, const Clock& clock, std::string program);

  // Opens the CSV output and computes the plan of the call.
  void hello(const PartInfo& part, std::string_view variant, Mode mode, Backend backend) override;
  void identity(const InputIdentity& id, std::optional<int> threads,
                std::string_view device) override;
  void begin(std::size_t run) override;
  void row(std::size_t run, std::span<const CsvField> fields) override;
  void warning(std::string_view message) override;
  void error(std::string_view message) override;
  void stop(StopKind kind, std::string_view message) override;
  void end() override;

  // Prints the summary and returns the exit code of the call: 3 after
  // stop environment, else the code of the log (13.10).
  [[nodiscard]] int finish(std::ostream& out);

 private:
  ResultWriterFactory* writers_;
  const RunOptions* options_;
  const InputOpener* files_;
  std::filesystem::path cases_dir_;
  Log* log_;
  const Clock* clock_;
  std::chrono::nanoseconds start_;
  std::string variant_;
  Mode mode_ = Mode::seq;
  Backend backend_ = Backend::serial;
  std::unique_ptr<ResultWriter> writer_;
  std::vector<PlannedCase> cases_;
  std::vector<PlannedRun> plan_;
  std::size_t status_column_ = 0;
  std::size_t failure_column_ = 0;
  std::size_t message_column_ = 0;
  std::string program_;
  std::optional<RunSummary> summary_;  // made by hello
  std::optional<StopKind> stopped_;
};

}  // namespace sagmal
