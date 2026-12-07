// The part "spgemm": its columns and the cases of one call, with the forms
// of each case (docs/architecture.md, 13.3, 15.3.2, 15.3.5, 15.3.6 and
// 15.6.4; DC9.1-2, DC9.1-15).

#include "sagmal/kernels/internal/spgemm_part.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/kernels/internal/kernel_inputs.hpp"
#include "sagmal/kernels/internal/spgemm_check.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"
#include "sagmal/kernels/internal/spgemm_small_cases.hpp"

namespace sagmal::spgemm {

namespace {

constexpr std::array<std::string_view, 6> columns{"p_semiring", "p_mask",           "p_input",
                                                  "q_products", "q_result_entries", "extra"};

using kernels::input_graph;
using kernels::input_small;

std::vector<CsvField> params_of(std::string_view semiring, std::string_view mask,
                                std::string_view input) {
  return {CsvField{std::string(semiring)}, CsvField{std::string(mask)},
          CsvField{std::string(input)}};
}

bool masked(std::string_view mask) noexcept { return mask != "none"; }

// The forms of a case (15.3.5): the cases without a mask run in the form seq
// only (A2); the masked cases on a graph of the group large run in the form
// kokkos only (DC9.1-15).
Forms forms_of(std::string_view mask, bool large_graph) noexcept {
  if (!masked(mask)) {
    return Forms::seq_only;
  }
  return large_graph ? Forms::kokkos_only : Forms::seq_and_kokkos;
}

// The keys of the cases without a mask on a graph, for the message of the
// group rule: "plus-second/none, plus-pair/none".
std::string unmasked_graph_keys() {
  std::string keys;
  for (const GraphCase& c : graph_cases) {
    if (!masked(c.mask)) {
      keys += (keys.empty() ? "" : ", ") + graph_case_key(c.semiring, c.mask);
    }
  }
  return keys;
}

// --mode seq with a --case that selects only masked cases on a graph of the
// group large: the cases function knows the reason, so the usage error is
// its own (15.3.5).
void check_large_selection(const RunOptions& options, const std::vector<PlannedCase>& selected) {
  if (options.mode != Mode::seq || !options.case_key.has_value() || selected.empty()) {
    return;
  }
  const bool any_seq = std::any_of(selected.begin(), selected.end(), [](const PlannedCase& c) {
    return forms_include(c.forms, Mode::seq);
  });
  if (!any_seq) {
    throw UsageError(
        "--case '" + text::ascii_only(*options.case_key) + "': on a graph of the group " +
        std::string(suite_group_name(SuiteGroup::large)) +
        ", the sequential form runs only the cases without a mask (" + unmasked_graph_keys() + ")");
  }
}

}  // namespace

const PartInfo& part_info() {
  static const PartInfo info{part_name, columns, true, &spgemm_cases};
  return info;
}

std::string graph_case_key(std::string_view semiring, std::string_view mask) {
  return std::string(semiring) + "/" + std::string(mask);
}

std::vector<PlannedCase> spgemm_cases(const RunOptions& options, const InputOpener& files,
                                      const std::filesystem::path& cases_dir) {
  std::vector<PlannedCase> cases;
  if (options.graph.has_value()) {
    // The group comes from the path of --graph, before any read (15.3.5).
    const bool large = suite_group(*options.graph) == SuiteGroup::large;
    for (const GraphCase& c : graph_cases) {
      PlannedCase planned{graph_case_key(c.semiring, c.mask),
                          params_of(c.semiring, c.mask, input_graph), std::nullopt};
      planned.forms = forms_of(c.mask, large);
      cases.push_back(std::move(planned));
    }
    std::vector<PlannedCase> selected = select_cases(std::move(cases), options.case_key);
    if (large) {
      check_large_selection(options, selected);
    }
    return selected;
  }
  const SmallCaseIndex index =
      read_small_case_index(files, cases_dir / std::string(small_case_folder));
  for (const SmallCaseLine& line : index.cases) {
    GraphIdentity identity;
    identity.name = display_name(line.a);
    identity.source = SourceKind::file;
    PlannedCase planned{line.key, params_of(line.semiring, line.mask, input_small), identity};
    // A masked small case keeps both forms (15.3.5).
    planned.forms = forms_of(line.mask, false);
    cases.push_back(std::move(planned));
  }
  return select_cases(std::move(cases), options.case_key);
}

}  // namespace sagmal::spgemm
