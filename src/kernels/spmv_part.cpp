// The part "spmv": its columns and the cases of one call
// (docs/architecture.md, 13.3, 13.7, 13.16 and 13.22).

#include "sagmal/kernels/internal/spmv_part.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/kernels/internal/small_cases.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"

namespace sagmal::spmv {

namespace {

constexpr std::array<std::string_view, 4> columns{"p_semiring", "p_mask", "p_input", "extra"};

std::vector<CsvField> params_of(std::string_view semiring, std::string_view mask,
                                std::string_view input) {
  return {CsvField{std::string(semiring)}, CsvField{std::string(mask)},
          CsvField{std::string(input)}};
}

}  // namespace

const PartInfo& part_info() {
  static const PartInfo info{"spmv", columns, true, &spmv_cases};
  return info;
}

std::string graph_case_key(std::string_view semiring, std::string_view mask) {
  return std::string(semiring) + "/" + std::string(mask);
}

std::vector<PlannedCase> spmv_cases(const RunOptions& options, const InputOpener& files,
                                    const std::filesystem::path& cases_dir) {
  std::vector<PlannedCase> cases;
  if (options.graph.has_value()) {
    for (const TestSemiringInfo& semiring : test_semirings()) {
      for (const std::string_view mask : graph_masks) {
        cases.push_back(PlannedCase{graph_case_key(semiring.key, mask),
                                    params_of(semiring.key, mask, input_graph), std::nullopt});
      }
    }
  } else {
    const SmallCaseIndex index =
        read_small_case_index(files, cases_dir / std::string(small_case_folder));
    for (const SmallCaseLine& line : index.cases) {
      GraphIdentity identity;
      identity.name = display_name(line.matrix);
      identity.source = SourceKind::file;
      cases.push_back(
          PlannedCase{line.key, params_of(line.semiring, line.mask, input_small), identity});
    }
  }
  return select_cases(std::move(cases), options.case_key);
}

}  // namespace sagmal::spmv
