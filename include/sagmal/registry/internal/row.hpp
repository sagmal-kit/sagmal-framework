// The outcome of one run and the one function that builds a CSV row
// (docs/architecture.md, 13.4 and 13.7; ADR-004, points 3 and 4). No Kokkos.

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/registry/internal/plan.hpp"

namespace sagmal {

// The graph columns of a row, with vertices and entries.
struct InputIdentity {
  GraphIdentity graph;  // hash 0 gives an empty graph_hash
  std::optional<index_t> vertices;
  std::optional<offset_t> entries;
};

struct RunOutcome {  // one run
  Status status = Status::ok;
  Failure failure = Failure::none;
  std::string message;
  std::optional<double> time_s, transfer_in_s, transfer_out_s, kernel_time_s;
  std::vector<CsvField> measures;  // c_, t_, q_ columns in the order of PartInfo::columns
  std::vector<std::pair<std::string, std::string>> extra;
  // A small case in the worker: the identity of its matrix, with its hash,
  // rows and entries (13.7, 13.22). It wins over PlannedCase::input.
  std::optional<InputIdentity> input;
};

enum class StopKind : std::uint8_t { input, environment };

// "input" or "environment".
[[nodiscard]] std::string_view stop_kind_name(StopKind kind) noexcept;

struct RowContext {        // the columns that do not depend on the run
  const BuildInfo& build;  // 13.12
  std::string_view part, variant;
  Mode mode;
  Backend backend;             // a real backend, never Backend::automatic; ignored for Mode::seq
  std::optional<int> threads;  // from identity; empty before it
  std::string device, cpu;
  std::optional<InputIdentity> input;  // from identity (a graph call); empty before it
  std::uint64_t seed;
};

// The common columns of 13.7, in the order of ADR-004, point 3.
[[nodiscard]] std::span<const std::string_view> common_columns() noexcept;

// The header of the CSV file of a part: the common columns of 13.7, then
// part.columns.
[[nodiscard]] std::vector<std::string> csv_columns(const PartInfo& part);

// The graph columns that the options give, before the worker sends its
// identity: name, source and params; hash 0, no vertices, no entries (13.7).
// Empty for a call without a graph.
[[nodiscard]] std::optional<InputIdentity> planned_identity(
    const std::optional<GraphSource>& source);

// The message cut to limits::max_message_bytes bytes, at the start of a
// UTF-8 sequence (13.4).
[[nodiscard]] std::string cut_message(std::string_view message);

// The one function that builds a row (13.7). The graph columns come from
// outcome.input, else from run->the_case->input (a small case), else from
// row.input. The part columns are the p_ values of the case, the measures
// (all empty if outcome.measures is empty) and extra. run can be null for a
// row without a case; its p_ fields and repetition are then empty.
// std::invalid_argument: the part has no column "extra" at its end, or the
// number of p_ values and measures does not fit its columns.
[[nodiscard]] std::vector<CsvField> make_row(const RowContext& row, const PartInfo& part,
                                             const PlannedRun* run, const RunOutcome& outcome);

}  // namespace sagmal
