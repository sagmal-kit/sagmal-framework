// The inputs of one K1 call, made once before the runs (docs/architecture.md,
// 13.9, 13.15, 13.18 and 13.22).

#include "sagmal/kernels/internal/spmv_prepare.hpp"

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/kernels/internal/kernel_prepare.hpp"
#include "sagmal/kernels/internal/small_cases.hpp"
#include "sagmal/kernels/internal/spmv_inputs.hpp"
#include "sagmal/kernels/internal/spmv_part.hpp"
#include "sagmal/registry/internal/result_file.hpp"

namespace sagmal::spmv {

namespace {

std::size_t semiring_index_of(const TestSemiringInfo* semiring) {
  return static_cast<std::size_t>(semiring - test_semirings().data());
}

const TestSemiringInfo* semiring_of_key(const std::string& key, const std::string& name) {
  const TestSemiringInfo* semiring = find_test_semiring(name);
  if (semiring == nullptr) {
    throw std::logic_error("the case '" + key + "' has the unknown semiring '" + name + "'");
  }
  return semiring;
}

// The p_ value at `position` of a planned case (13.7: p_semiring, p_mask).
std::string param_text(const PlannedCase& planned, std::size_t position) {
  if (position >= planned.params.size()) {
    throw std::logic_error("the case '" + planned.key + "' has too few p_ values");
  }
  const CsvField& field = planned.params[position];
  if (field.kind != CsvField::Kind::text) {
    throw std::logic_error("the case '" + planned.key + "' has a p_ value that is not text");
  }
  return field.text;
}

void prepare_graph(const WorkerContext& context, const GraphSource& graph, PreparedInput& input) {
  const RunOptions& options = context.options;
  LoadedGraph loaded = context.graphs.read(spmv_graph_request(graph, options.seed));
  input.graph = std::make_unique<Graph>(std::move(loaded.graph));
  input.identity = InputIdentity{loaded.identity, input.graph->vertices(), input.graph->entries()};
  input.seed = options.seed;
  const std::optional<ReferenceData> reference =
      kernels::read_reference(context, graph, loaded.identity.hash);
  const CsrView<weight_t> matrix = input.graph->weighted();
  const std::string result_input = result_input_name(loaded.identity);

  // One mask serves all semirings, and one x serves all masks (13.15).
  std::map<std::string, std::span<const mask_t>> masks;
  std::map<const TestSemiringInfo*, std::span<const std::uint64_t>> xs;
  for (const PlannedCase& planned : input.cases) {
    const TestSemiringInfo& semiring = *semiring_of_key(planned.key, param_text(planned, 0));
    const std::string mask_key = param_text(planned, 1);
    auto found = masks.find(mask_key);
    if (found == masks.end()) {
      input.masks.push_back(spmv_mask(mask_key, matrix.rows, input.seed));
      found = masks.emplace(mask_key, input.masks.back()).first;
    }
    auto x = xs.find(&semiring);
    if (x == xs.end()) {
      input.x_words.push_back(spmv_x_words(semiring, matrix.cols, input.seed));
      x = xs.emplace(&semiring, input.x_words.back()).first;
    }
    PreparedCase prepared;
    prepared.semiring = &semiring;
    prepared.semiring_index = semiring_index_of(&semiring);
    prepared.matrix = matrix;
    prepared.x = x->second;
    prepared.mask = found->second;
    prepared.expected =
        resolve_graph_expected(reference.has_value() ? &*reference : nullptr, planned.key,
                               input.seed, checked_rows(matrix.rows, prepared.mask));
    prepared.result_input = result_input;
    input.prepared.push_back(std::move(prepared));
  }
}

void prepare_small(const WorkerContext& context, PreparedInput& input) {
  const std::filesystem::path folder = context.cases_dir / std::string(small_case_folder);
  const SmallCaseIndex index = read_small_case_index(context.files, folder);
  input.seed = index.seed;
  input.small_cases = true;
  // The identity message of a call without a graph: the rows take the graph
  // columns of each case from its own matrix (13.7, 13.22).
  input.identity.graph.name = std::string(input_small);

  std::map<std::string, const SmallCaseLine*> lines;
  for (const SmallCaseLine& line : index.cases) {
    lines.emplace(line.key, &line);
  }
  std::map<std::filesystem::path, std::size_t> matrix_of_file;
  std::vector<InputIdentity> identities;
  for (const PlannedCase& planned : input.cases) {
    const auto found = lines.find(planned.key);
    if (found == lines.end()) {
      throw std::logic_error("the case '" + planned.key + "' is not in the index");
    }
    const SmallCaseLine& line = *found->second;
    SmallCaseData data = read_small_case(context.files, folder, line);
    auto matrix_found = matrix_of_file.find(line.matrix);
    if (matrix_found == matrix_of_file.end()) {
      auto matrix = std::make_unique<CsrMatrix<weight_t>>(std::move(data.matrix));
      GraphIdentity graph;
      graph.name = display_name(line.matrix);
      graph.source = SourceKind::file;
      graph.hash = matrix_hash(*matrix);
      identities.push_back(InputIdentity{graph, matrix->rows(), matrix->entries()});
      input.matrices.push_back(std::move(matrix));
      matrix_found = matrix_of_file.emplace(line.matrix, input.matrices.size() - 1).first;
    }
    const TestSemiringInfo& semiring = *semiring_of_key(line.key, line.semiring);
    PreparedCase prepared;
    prepared.semiring = &semiring;
    prepared.semiring_index = semiring_index_of(&semiring);
    prepared.matrix = input.matrices[matrix_found->second]->view();
    input.x_words.push_back(std::move(data.x));
    prepared.x = input.x_words.back();
    input.masks.push_back(std::move(data.mask));
    prepared.mask = input.masks.back();
    prepared.expected = Expected{std::move(data.expected)};
    prepared.input = identities[matrix_found->second];
    prepared.result_input = std::string(input_small);
    input.prepared.push_back(std::move(prepared));
  }
}

}  // namespace

PreparedInput prepare_spmv(const WorkerContext& context) {
  PreparedInput input;
  input.cases = context.part.cases(context.options, context.files, context.cases_dir);
  input.prepared.reserve(input.cases.size());
  const std::optional<GraphSource>& graph = context.options.graph;
  if (graph.has_value()) {
    prepare_graph(context, *graph, input);
  } else {
    prepare_small(context, input);
  }
  return input;
}

}  // namespace sagmal::spmv
