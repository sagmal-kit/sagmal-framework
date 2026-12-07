// The inputs of one K2 call, made once before the runs (docs/architecture.md,
// 15.3.1, 15.3.6, 15.5.1 and 15.6).

#include "sagmal/kernels/internal/spgemm_prepare.hpp"

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/kernels/internal/kernel_inputs.hpp"
#include "sagmal/kernels/internal/kernel_prepare.hpp"
#include "sagmal/kernels/internal/spgemm_check.hpp"
#include "sagmal/kernels/internal/spgemm_inputs.hpp"
#include "sagmal/kernels/internal/spgemm_small_cases.hpp"
#include "sagmal/registry/internal/result_file.hpp"

namespace sagmal::spgemm {

namespace {

// The p_mask values of the cases on a graph (15.3.2): no mask (then the
// product is R times A), or the pattern of A.
constexpr std::string_view no_mask = "none";
constexpr std::string_view mask_a = "a";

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

// The p_ value at `position` of a planned case (15.3.6: p_semiring, p_mask).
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

// True for each case that the plan of this worker runs (15.3.5).
std::vector<bool> planned_cases(const PreparedInput& input) {
  std::vector<bool> planned(input.cases.size(), false);
  for (const PlannedRun& run : input.plan) {
    planned[static_cast<std::size_t>(run.the_case - input.cases.data())] = true;
  }
  return planned;
}

// A matrix without values as the view type of PreparedCase (R, 15.3.1). A
// semiring that reads the values of this side never gets it.
CsrView<weight_t> without_values(const CsrMatrix<pattern_t>& m) {
  return CsrView<weight_t>{m.rows(), m.cols(), m.row_ptr(), m.col_idx(), {}};
}

// A logic check of the preparation: a side whose values the semiring reads
// has one value for each entry.
void require_values(const PlannedCase& planned, const TestSemiringInfo& semiring,
                    const PreparedCase& prepared) {
  const auto has_values = [](const CsrView<weight_t>& m) {
    return m.values.size() == static_cast<std::size_t>(m.entries());
  };
  if ((semiring.a_values && !has_values(prepared.a)) ||
      (semiring.b_values && !has_values(prepared.b))) {
    throw std::logic_error("the case '" + planned.key +
                           "' reads values of a matrix without values");
  }
}

void prepare_graph(const WorkerContext& context, const GraphSource& source, PreparedInput& input) {
  const RunOptions& options = context.options;
  LoadedGraph loaded = context.graphs.read(kernels::graph_request(source, options.seed));
  input.graph = std::make_unique<Graph>(std::move(loaded.graph));
  const Graph& graph = *input.graph;
  input.identity = InputIdentity{loaded.identity, graph.vertices(), graph.entries()};
  input.seed = options.seed;
  const std::optional<ReferenceData> reference =
      kernels::read_reference(context, source, loaded.identity.hash);
  const ReferenceData* data = reference.has_value() ? &*reference : nullptr;
  // A = the graph with its weights; B = A; M = the pattern of A (15.3.1).
  const CsrView<weight_t> a = graph.weighted();
  const std::string result_input = result_input_name(loaded.identity);

  // q_products, each computed once and only if a planned case needs it
  // (15.3.6; DC9.1-1).
  std::optional<std::optional<offset_t>> masked_products;
  std::optional<offset_t> unmasked;
  const std::vector<bool> planned = planned_cases(input);
  for (std::size_t i = 0; i < input.cases.size(); ++i) {
    if (!planned[i]) {
      continue;
    }
    const PlannedCase& the_case = input.cases[i];
    const TestSemiringInfo& semiring = *semiring_of_key(the_case.key, param_text(the_case, 0));
    const std::string mask_key = param_text(the_case, 1);
    PreparedCase& prepared = input.prepared[i];
    prepared.semiring = &semiring;
    prepared.semiring_index = semiring_index_of(&semiring);
    prepared.result_input = result_input;
    if (mask_key == no_mask) {
      // C = R (x) A (15.3.1): R has no values.
      if (!input.groups) {
        input.groups = std::make_unique<CsrMatrix<pattern_t>>(group_matrix(graph.vertices()));
        unmasked = unmasked_products(input.groups->view(), a.row_ptr);
      }
      prepared.a = without_values(*input.groups);
      prepared.b = a;
      prepared.products = unmasked;
      prepared.expected = kernels::resolve_graph_expected(data, part_name, input_rule, the_case.key,
                                                          input.seed, std::nullopt);
    } else if (mask_key == mask_a) {
      // C = A (x) A with the mask A: one matrix for A, B and M (15.5.3).
      prepared.a = a;
      prepared.b = a;
      prepared.mask = pattern_view(a);
      prepared.b_is_a = true;
      prepared.mask_is_a = true;
      if (!masked_products.has_value()) {
        std::optional<offset_t> products = stored_masked_products(data);
        if (!products.has_value() && graph.symmetric() && graph.entries() <= max_counted_entries) {
          products = symmetric_masked_products(graph.pattern());
        }
        masked_products = products;
      }
      prepared.products = *masked_products;
      prepared.expected = kernels::resolve_graph_expected(data, part_name, input_rule, the_case.key,
                                                          input.seed, a.entries());
    } else {
      throw std::logic_error("the case '" + the_case.key + "' has the unknown mask '" + mask_key +
                             "'");
    }
    require_values(the_case, semiring, prepared);
  }
}

void prepare_small(const WorkerContext& context, PreparedInput& input) {
  const std::filesystem::path folder = context.cases_dir / std::string(small_case_folder);
  const SmallCaseIndex index = read_small_case_index(context.files, folder);
  input.seed = index.seed;
  input.small_cases = true;
  // The identity message of a call without a graph: the rows take the graph
  // columns of each case from its own A (13.7, 15.6.4).
  input.identity.graph.name = std::string(kernels::input_small);

  std::map<std::string, const SmallCaseLine*> lines;
  for (const SmallCaseLine& line : index.cases) {
    lines.emplace(line.key, &line);
  }
  // One copy of each matrix file and each mask file (15.5.1). The flag b_is_a
  // follows the file names of the index.
  std::map<std::filesystem::path, std::size_t> matrix_of_file;
  std::map<std::filesystem::path, std::size_t> mask_of_file;
  std::vector<InputIdentity> identities;  // one for each matrix in input.matrices
  const auto keep_matrix = [&](const std::filesystem::path& file, CsrMatrix<weight_t>&& matrix) {
    auto found = matrix_of_file.find(file);
    if (found == matrix_of_file.end()) {
      auto kept = std::make_unique<CsrMatrix<weight_t>>(std::move(matrix));
      GraphIdentity graph;
      graph.name = display_name(file);
      graph.source = SourceKind::file;
      graph.hash = matrix_hash(*kept);
      identities.push_back(InputIdentity{graph, kept->rows(), kept->entries()});
      input.matrices.push_back(std::move(kept));
      found = matrix_of_file.emplace(file, input.matrices.size() - 1).first;
    }
    return found->second;
  };

  const std::vector<bool> planned = planned_cases(input);
  for (std::size_t i = 0; i < input.cases.size(); ++i) {
    if (!planned[i]) {
      continue;
    }
    const PlannedCase& the_case = input.cases[i];
    const auto found = lines.find(the_case.key);
    if (found == lines.end()) {
      throw std::logic_error("the case '" + the_case.key + "' is not in the index");
    }
    const SmallCaseLine& line = *found->second;
    SmallCaseData data = read_small_case(context.files, folder, line);
    const TestSemiringInfo& semiring = *semiring_of_key(line.key, line.semiring);
    PreparedCase& prepared = input.prepared[i];
    prepared.semiring = &semiring;
    prepared.semiring_index = semiring_index_of(&semiring);

    const std::size_t a_index = keep_matrix(line.a, std::move(data.a));
    prepared.b_is_a = line.b == line.a;
    const std::size_t b_index = prepared.b_is_a ? a_index : keep_matrix(line.b, std::move(data.b));
    prepared.a = input.matrices[a_index]->view();
    prepared.b = input.matrices[b_index]->view();
    if (data.mask.has_value()) {
      auto mask = mask_of_file.find(line.mask_file);
      if (mask == mask_of_file.end()) {
        input.masks.push_back(std::make_unique<CsrMatrix<pattern_t>>(std::move(*data.mask)));
        mask = mask_of_file.emplace(line.mask_file, input.masks.size() - 1).first;
      }
      prepared.mask = input.masks[mask->second]->view();
      // A mask file is never the file of A (15.6.3), so mask_is_a stays false.
      prepared.products = line.products;
      prepared.expected = kernels::Expected{std::move(data.expected.words)};
    } else {
      prepared.products = unmasked_products(pattern_view(prepared.a), prepared.b.row_ptr);
      prepared.expected =
          kernels::Expected{std::move(data.expected.row_ptr), std::move(data.expected.col_idx),
                            std::move(data.expected.words)};
    }
    prepared.input = identities[a_index];
    prepared.result_input = std::string(kernels::input_small);
    require_values(the_case, semiring, prepared);
  }
}

}  // namespace

PreparedInput prepare_spgemm(const WorkerContext& context) {
  PreparedInput input;
  input.cases = context.part.cases(context.options, context.files, context.cases_dir);
  // The plan of the mode of this worker (15.3.5). The runs point into
  // input.cases, which does not change after this line.
  input.plan = plan_runs(input.cases, context.options.repetitions, context.row.mode);
  input.prepared.resize(input.cases.size());
  const std::optional<GraphSource>& graph = context.options.graph;
  if (graph.has_value()) {
    prepare_graph(context, *graph, input);
  } else {
    prepare_small(context, input);
  }
  return input;
}

}  // namespace sagmal::spgemm
