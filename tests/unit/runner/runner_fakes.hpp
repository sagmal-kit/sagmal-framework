// Fakes for the unit tests of the runner (docs/architecture.md, 13.8 and
// 13.9; rules/layer-1/design-patterns.md, dependency injection): two parts
// with fixed cases, a scripted worker process, a CSV writer in memory and
// a sink that records the calls of a worker.

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "runner/channel.hpp"
#include "runner/process.hpp"
#include "runner/sinks.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal::testing {

// A kernel part with two cases ("plus-times/none", "plus-times/random") and
// a graph algorithm part with one case ("graph"), in the form of 13.3.
inline constexpr std::array<std::string_view, 4> kernel_columns{"p_semiring", "p_mask", "p_input",
                                                                "extra"};
inline constexpr std::array<std::string_view, 4> problem_columns{"c_kernel_calls", "c_rounds",
                                                                 "q_components", "extra"};

inline std::vector<PlannedCase> kernel_cases(const RunOptions& options,
                                             const InputOpener& /*files*/,
                                             const std::filesystem::path& /*cases_dir*/) {
  std::vector<PlannedCase> cases;
  for (const std::string_view mask : {"none", "random"}) {
    PlannedCase c;
    c.key = "plus-times/" + std::string(mask);
    c.params = {std::string("plus-times"), std::string(mask),
                std::string(options.graph.has_value() ? "graph" : "small")};
    cases.push_back(std::move(c));
  }
  return select_cases(std::move(cases), options.case_key);
}

inline std::vector<PlannedCase> problem_cases(const RunOptions& /*options*/,
                                              const InputOpener& /*files*/,
                                              const std::filesystem::path& /*cases_dir*/) {
  return {PlannedCase{"graph", {}, std::nullopt}};
}

inline std::vector<PlannedCase> unreadable_cases(const RunOptions& /*options*/,
                                                 const InputOpener& /*files*/,
                                                 const std::filesystem::path& /*cases_dir*/) {
  throw InputError("index.txt", "the small cases are not in the place of the build");
}

inline const PartInfo kernel_part{"spmv", kernel_columns, true, &kernel_cases};
inline const PartInfo problem_part{"fastsv", problem_columns, false, &problem_cases};
inline const PartInfo unreadable_part{"spmv", kernel_columns, true, &unreadable_cases};

// One step of a scripted worker.
struct Step {
  enum class Kind : std::uint8_t { line, end_of_channel, deadline, interrupted } kind;
  std::string line;
};

inline Step line(std::string text) { return Step{Step::Kind::line, std::move(text)}; }
inline Step eof() { return Step{Step::Kind::end_of_channel, {}}; }
inline Step deadline() { return Step{Step::Kind::deadline, {}}; }
inline Step interrupt() { return Step{Step::Kind::interrupted, {}}; }

// A message line without its LF.
inline std::string msg(MessageTag tag, std::vector<std::string> fields = {}) {
  std::string text = encode_message(tag, fields);
  text.pop_back();
  return text;
}

struct Script {
  std::vector<Step> steps;
  ExitStatus status{0, std::nullopt};
  bool exits = true;  // false: wait() reaches its deadline
};

struct WorkerRecord {
  std::vector<std::string> args;
  int terminated = 0;
};

class FakeProcess final : public WorkerProcess {
 public:
  FakeProcess(Script script, WorkerRecord& record) : script_(std::move(script)), record_(&record) {}
  Event read_line(std::string& out, std::chrono::steady_clock::time_point /*deadline*/) override {
    if (next_ >= script_.steps.size()) {
      return Event::end_of_channel;
    }
    const Step& step = script_.steps[next_++];
    switch (step.kind) {
      case Step::Kind::line:
        out = step.line;
        return Event::line;
      case Step::Kind::end_of_channel:
        return Event::end_of_channel;
      case Step::Kind::deadline:
        return Event::deadline;
      case Step::Kind::interrupted:
        return Event::interrupted;
    }
    return Event::end_of_channel;
  }
  void terminate(std::chrono::nanoseconds /*grace*/) override { ++record_->terminated; }
  ExitStatus wait(std::chrono::steady_clock::time_point /*deadline*/) override {
    return script_.exits ? script_.status : ExitStatus{};
  }

 private:
  Script script_;
  WorkerRecord* record_;
  std::size_t next_ = 0;
};

// Gives the scripts in order, one for each started worker.
class FakeLauncher final : public ProcessLauncher {
 public:
  void add(Script script) { scripts_.push_back(std::move(script)); }
  std::unique_ptr<WorkerProcess> start(std::span<const std::string> args) override {
    if (started_ >= scripts_.size()) {
      throw EnvironmentError("no script left for a worker");
    }
    records.push_back(WorkerRecord{std::vector<std::string>(args.begin(), args.end()), 0});
    return std::make_unique<FakeProcess>(scripts_[started_++], records.back());
  }
  [[nodiscard]] bool interrupted() const noexcept override {
    return interrupt_after >= 0 && started_ >= static_cast<std::size_t>(interrupt_after);
  }
  std::deque<WorkerRecord> records;  // a deque keeps the references of the processes valid
  // >= 0: interrupted() is true once this number of workers started.
  int interrupt_after = -1;

 private:
  std::vector<Script> scripts_;
  std::size_t started_ = 0;
};

// The rows in memory: for each row the text of each field without CSV
// quotes (channel_field).
class MemoryWriter final : public ResultWriter {
 public:
  MemoryWriter(std::vector<std::string> columns, std::vector<std::vector<std::string>>& rows,
               int fail_after)
      : columns_(std::move(columns)), rows_(&rows), fail_after_(fail_after) {}
  void write_row(std::span<const CsvField> row) override {
    if (row.size() != columns_.size()) {
      throw std::invalid_argument("field count");
    }
    if (fail_after_ >= 0 && static_cast<int>(rows_->size()) >= fail_after_) {
      throw IoError("out.csv", "cannot write a row");
    }
    std::vector<std::string> text;
    for (const CsvField& f : row) {
      text.push_back(channel_field(f));  // without CSV quotes
    }
    rows_->push_back(std::move(text));
  }

 private:
  std::vector<std::string> columns_;
  std::vector<std::vector<std::string>>* rows_;
  int fail_after_;
};

class MemoryWriterFactory final : public ResultWriterFactory {
 public:
  std::unique_ptr<ResultWriter> open(const std::optional<std::filesystem::path>& /*csv*/,
                                     std::vector<std::string> names) override {
    ++opened;
    if (refuse) {
      throw InputError("out.csv", "the header of the file is not the header of the part");
    }
    columns = names;
    return std::make_unique<MemoryWriter>(std::move(names), rows, fail_after);
  }
  // The field of one row by column name.
  [[nodiscard]] std::string field(std::size_t row, std::string_view column) const {
    for (std::size_t i = 0; i < columns.size(); ++i) {
      if (columns[i] == column) {
        return rows.at(row).at(i);
      }
    }
    return "<no column>";
  }
  std::vector<std::string> columns;
  std::vector<std::vector<std::string>> rows;
  int opened = 0;
  bool refuse = false;
  int fail_after = -1;  // >= 0: the write of row number fail_after throws IoError
};

// The channel text of a worker row of `part` with the given status columns;
// the other fields are empty.
inline std::vector<std::string> row_fields(const PartInfo& part, std::size_t run,
                                           std::string_view status, std::string_view failure,
                                           std::string_view message) {
  const auto names = csv_columns(part);
  std::vector<std::string> fields{std::to_string(run)};
  for (const std::string& name : names) {
    if (name == "status") {
      fields.emplace_back(status);
    } else if (name == "failure") {
      fields.emplace_back(failure);
    } else if (name == "message") {
      fields.emplace_back(message);
    } else if (name == "part") {
      fields.emplace_back(part.name);
    } else {
      fields.emplace_back();
    }
  }
  return fields;
}

}  // namespace sagmal::testing
