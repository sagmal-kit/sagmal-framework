// The sinks of a worker (docs/architecture.md, 13.4 and 13.6; ADR-009,
// point 6).

#include "runner/sinks.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "runner/channel.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal {

namespace {

std::string optional_int(std::optional<std::int64_t> value) {
  return value.has_value() ? text::format_int(*value) : std::string{};
}

std::size_t column_index(std::span<const std::string> columns, std::string_view name) {
  const auto it = std::find(columns.begin(), columns.end(), name);
  if (it == columns.end()) {
    throw std::logic_error("the CSV columns have no column '" + std::string(name) + "'");
  }
  return static_cast<std::size_t>(it - columns.begin());
}

}  // namespace

StandardResultWriterFactory::StandardResultWriterFactory(std::ostream& stdout_stream)
    : stdout_(&stdout_stream) {}

std::unique_ptr<ResultWriter> StandardResultWriterFactory::open(
    const std::optional<std::filesystem::path>& csv, std::vector<std::string> columns) {
  if (csv.has_value() && !names_standard_output(*csv)) {
    return std::make_unique<CsvFileWriter>(*csv, std::move(columns));
  }
  return std::make_unique<CsvStreamWriter>(*stdout_, "standard output", std::move(columns),
                                           CsvHeader::write);
}

bool names_standard_output(const std::filesystem::path& csv) {
  // Descriptor 1 of the supervisor points to stderr (13.8), so these names
  // must reach the kept stdout, not the file system.
  return csv == "/dev/stdout" || csv == "/dev/fd/1" || csv == "/proc/self/fd/1";
}

ChannelWriteError::ChannelWriteError()
    : std::runtime_error("cannot write to the channel of the supervisor") {}

ChannelSink::ChannelSink(Write write) : write_(std::move(write)) {}

void ChannelSink::send(MessageTag tag, std::span<const std::string> fields) {
  const std::string line = encode_message(tag, fields);
  if (!write_(line)) {
    throw ChannelWriteError();
  }
}

void ChannelSink::hello(const PartInfo& part, std::string_view variant, Mode mode,
                        Backend backend) {
  const std::vector<std::string> fields{
      text::format_int(channel_protocol_version), std::string(part.name), std::string(variant),
      std::string(mode_name(mode)), std::string(backend_name(backend))};
  send(MessageTag::hello, fields);
}

void ChannelSink::identity(const InputIdentity& id, std::optional<int> threads,
                           std::string_view device) {
  std::vector<std::string> fields(6);
  if (!id.graph.name.empty()) {
    fields[0] = id.graph.name;
    fields[1] = std::string(source_kind_name(id.graph.source));
    fields[2] = id.graph.params;
    fields[3] = id.graph.hash != 0 ? text::format_hex16(id.graph.hash) : std::string{};
    fields[4] = id.vertices.has_value() ? text::format_int(static_cast<std::int64_t>(*id.vertices))
                                        : std::string{};
    fields[5] = id.entries.has_value() ? text::format_int(static_cast<std::int64_t>(*id.entries))
                                       : std::string{};
  }
  fields.push_back(threads.has_value() ? optional_int(*threads) : std::string{});
  fields.emplace_back(device);
  send(MessageTag::identity, fields);
}

void ChannelSink::begin(std::size_t run) {
  const std::vector<std::string> fields{text::format_uint(run)};
  send(MessageTag::begin, fields);
}

void ChannelSink::row(std::size_t run, std::span<const CsvField> fields) {
  std::vector<std::string> out;
  out.reserve(fields.size() + 1);
  out.push_back(text::format_uint(run));
  for (const CsvField& field : fields) {
    out.push_back(channel_field(field));
  }
  send(MessageTag::row, out);
}

void ChannelSink::warning(std::string_view message) {
  const std::vector<std::string> fields{std::string(message)};
  send(MessageTag::warn, fields);
}

void ChannelSink::error(std::string_view message) {
  const std::vector<std::string> fields{std::string(message)};
  send(MessageTag::fail, fields);
}

void ChannelSink::stop(StopKind kind, std::string_view message) {
  const std::vector<std::string> fields{std::string(stop_kind_name(kind)), std::string(message)};
  send(MessageTag::stop, fields);
}

void ChannelSink::end() { send(MessageTag::end, {}); }

DirectSink::DirectSink(ResultWriterFactory& writers, const RunOptions& options,
                       const InputOpener& files, std::filesystem::path cases_dir, Log& log,
                       const Clock& clock, std::string program)
    : writers_(&writers),
      options_(&options),
      files_(&files),
      cases_dir_(std::move(cases_dir)),
      log_(&log),
      clock_(&clock),
      start_(clock.now()),
      program_(std::move(program)) {}

void DirectSink::hello(const PartInfo& part, std::string_view variant, Mode mode, Backend backend) {
  variant_ = std::string(variant);
  mode_ = mode;
  backend_ = backend;
  std::vector<std::string> columns = csv_columns(part);
  status_column_ = column_index(columns, "status");
  failure_column_ = column_index(columns, "failure");
  message_column_ = column_index(columns, "message");
  cases_ = part.cases(*options_, *files_, cases_dir_);
  plan_ = plan_runs(cases_, options_->repetitions, mode);
  RunOptions all = *options_;
  all.case_key.reset();
  const bool with_case = part.cases(all, *files_, cases_dir_).size() > 1;
  summary_.emplace(*log_, *options_, program_, with_case);
  writer_ = writers_->open(options_->csv, std::move(columns));
}

void DirectSink::identity(const InputIdentity& /*id*/, std::optional<int> /*threads*/,
                          std::string_view /*device*/) {}

void DirectSink::begin(std::size_t /*run*/) {}

void DirectSink::row(std::size_t run, std::span<const CsvField> fields) {
  if (writer_ == nullptr || !summary_.has_value()) {
    throw std::logic_error("a row before the hello of the worker");
  }
  writer_->write_row(fields);
  const auto status = status_from_name(channel_field(fields[status_column_]));
  const auto failure = failure_from_name(channel_field(fields[failure_column_]));
  const std::string message = channel_field(fields[message_column_]);
  const PlannedCase* the_case = run < plan_.size() ? plan_[run].the_case : nullptr;
  summary_->add(RowVerdict{variant_, mode_, backend_, the_case, status.value_or(Status::fail),
                           failure.value_or(Failure::none), message});
}

void DirectSink::warning(std::string_view message) { log_->warn(message); }

void DirectSink::error(std::string_view message) { log_->fail(message); }

void DirectSink::stop(StopKind kind, std::string_view message) {
  stopped_ = kind;
  log_->fail(message);
}

void DirectSink::end() {}

int DirectSink::finish(std::ostream& out) {
  if (summary_.has_value()) {
    summary_->print(out, clock_->now() - start_);
  } else {
    log_->print_summary(out);
  }
  if (stopped_ == StopKind::environment) {
    return 3;
  }
  return log_->exit_code();
}

}  // namespace sagmal
