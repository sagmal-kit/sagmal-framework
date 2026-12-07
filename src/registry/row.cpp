// The one function that builds a CSV row (docs/architecture.md, 13.7;
// ADR-004, points 3 and 4).

#include "sagmal/registry/internal/row.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/verdict.hpp"

namespace sagmal {

namespace {

// ADR-004, point 3.
constexpr std::array<std::string_view, 28> common_column_names{
    "schema",           "framework_version",
    "framework_commit", "part",
    "variant",          "mode",
    "backend",          "threads",
    "device",           "cpu",
    "compiler",         "build_type",
    "kokkos_version",   "graph",
    "graph_source",     "graph_params",
    "graph_hash",       "vertices",
    "entries",          "seed",
    "repetition",       "status",
    "failure",          "message",
    "time_s",           "transfer_in_s",
    "transfer_out_s",   "kernel_time_s"};

constexpr std::string_view extra_column = "extra";

// An empty text is an empty field ("does not apply").
CsvField text_field(std::string_view text) {
  if (text.empty()) {
    return {};
  }
  return std::string(text);
}

template <class T>
CsvField optional_field(const std::optional<T>& value) {
  if (!value.has_value()) {
    return {};
  }
  if constexpr (std::is_floating_point_v<T>) {
    return static_cast<double>(*value);
  } else {
    return static_cast<std::int64_t>(*value);
  }
}

void add_graph_fields(std::vector<CsvField>& fields, const GraphIdentity* graph,
                      std::optional<index_t> vertices, std::optional<offset_t> entries) {
  if (graph == nullptr) {
    fields.insert(fields.end(), 6, CsvField{});
    return;
  }
  fields.push_back(text_field(graph->name));
  fields.push_back(text_field(graph->name.empty() ? "" : source_kind_name(graph->source)));
  fields.push_back(text_field(graph->params));
  fields.push_back(graph->hash == 0 ? CsvField{} : CsvField{text::format_hex16(graph->hash)});
  fields.push_back(optional_field(vertices));
  fields.push_back(optional_field(entries));
}

std::size_t param_columns(std::span<const std::string_view> columns) {
  std::size_t count = 0;
  while (count < columns.size() && columns[count].substr(0, 2) == "p_") {
    ++count;
  }
  return count;
}

}  // namespace

std::string_view stop_kind_name(StopKind kind) noexcept {
  return kind == StopKind::input ? "input" : "environment";
}

std::span<const std::string_view> common_columns() noexcept { return common_column_names; }

std::vector<std::string> csv_columns(const PartInfo& part) {
  std::vector<std::string> columns(common_column_names.begin(), common_column_names.end());
  columns.insert(columns.end(), part.columns.begin(), part.columns.end());
  return columns;
}

std::optional<InputIdentity> planned_identity(const std::optional<GraphSource>& source) {
  if (!source.has_value()) {
    return std::nullopt;
  }
  InputIdentity identity;
  if (source->kind == SourceKind::file) {
    identity.graph.name = display_name(source->file);
    identity.graph.source = SourceKind::file;
  } else {
    const GeneratorSpec& spec = source->generator;
    identity.graph.name = spec.name;
    identity.graph.source = SourceKind::generator;
    identity.graph.params = canonical_params(spec);
  }
  return identity;
}

std::string cut_message(std::string_view message) {
  if (message.size() <= limits::max_message_bytes) {
    return std::string(message);
  }
  // Do not cut inside a UTF-8 sequence: go back over continuation bytes.
  std::size_t end = limits::max_message_bytes;
  while (end > 0 && (static_cast<unsigned char>(message[end]) & 0xC0U) == 0x80U) {
    --end;
  }
  return std::string(message.substr(0, end));
}

std::vector<CsvField> make_row(const RowContext& row, const PartInfo& part, const PlannedRun* run,
                               const RunOutcome& outcome) {
  if (part.columns.empty() || part.columns.back() != extra_column) {
    throw std::invalid_argument("make_row: the last column of part '" + std::string(part.name) +
                                "' is not 'extra'");
  }
  if (row.mode == Mode::all) {
    throw std::invalid_argument("make_row: the mode of a row is seq or kokkos");
  }
  const bool seq = row.mode == Mode::seq;
  if (!seq && row.backend == Backend::automatic) {
    throw std::invalid_argument("make_row: a Kokkos row needs a real backend");
  }
  const std::size_t params = param_columns(part.columns);
  const std::size_t measures = part.columns.size() - 1 - params;
  if (run != nullptr && run->the_case->params.size() != params) {
    throw std::invalid_argument("make_row: the case has " +
                                std::to_string(run->the_case->params.size()) +
                                " p_ values; the part has " + std::to_string(params));
  }
  if (!outcome.measures.empty() && outcome.measures.size() != measures) {
    throw std::invalid_argument("make_row: the outcome has " +
                                std::to_string(outcome.measures.size()) +
                                " measures; the part has " + std::to_string(measures));
  }

  std::vector<CsvField> fields;
  fields.reserve(common_column_names.size() + part.columns.size());
  fields.emplace_back(static_cast<std::int64_t>(csv_schema));
  fields.push_back(text_field(row.build.version));
  fields.push_back(text_field(row.build.commit));
  fields.push_back(text_field(row.part));
  fields.push_back(text_field(row.variant));
  fields.push_back(text_field(mode_name(row.mode)));
  fields.push_back(text_field(seq ? std::string_view("none") : backend_name(row.backend)));
  fields.push_back(seq ? CsvField{} : optional_field(row.threads));
  fields.push_back(text_field(row.device));
  fields.push_back(text_field(row.cpu));
  fields.push_back(text_field(row.build.compiler));
  fields.push_back(text_field(row.build.build_type));
  fields.push_back(text_field(row.build.kokkos_version));

  if (outcome.input.has_value()) {
    add_graph_fields(fields, &outcome.input->graph, outcome.input->vertices,
                     outcome.input->entries);
  } else if (run != nullptr && run->the_case->input.has_value()) {
    add_graph_fields(fields, &*run->the_case->input, std::nullopt, std::nullopt);
  } else if (row.input.has_value()) {
    add_graph_fields(fields, &row.input->graph, row.input->vertices, row.input->entries);
  } else {
    add_graph_fields(fields, nullptr, std::nullopt, std::nullopt);
  }

  fields.emplace_back(row.seed);
  fields.push_back(run == nullptr ? CsvField{}
                                  : CsvField{static_cast<std::int64_t>(run->repetition)});
  fields.push_back(text_field(status_name(outcome.status)));
  fields.push_back(text_field(failure_name(outcome.failure)));
  fields.push_back(text_field(cut_message(outcome.message)));
  fields.push_back(optional_field(outcome.time_s));
  fields.push_back(seq ? CsvField{} : optional_field(outcome.transfer_in_s));
  fields.push_back(seq ? CsvField{} : optional_field(outcome.transfer_out_s));
  fields.push_back(optional_field(outcome.kernel_time_s));

  if (run != nullptr) {
    fields.insert(fields.end(), run->the_case->params.begin(), run->the_case->params.end());
  } else {
    fields.insert(fields.end(), params, CsvField{});
  }
  if (outcome.measures.empty()) {
    fields.insert(fields.end(), measures, CsvField{});
  } else {
    fields.insert(fields.end(), outcome.measures.begin(), outcome.measures.end());
  }
  fields.push_back(outcome.extra.empty() ? CsvField{} : CsvField{format_extra(outcome.extra)});
  return fields;
}

}  // namespace sagmal
