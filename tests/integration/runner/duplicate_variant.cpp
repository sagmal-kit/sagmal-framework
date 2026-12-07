// The variants of the program runner_duplicate_program: two variants of one
// part with the same name. The program must stop before it reads the
// options (docs/architecture.md, 13.3).

#include <array>
#include <filesystem>
#include <string_view>
#include <vector>

#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/registry.hpp"

namespace {

constexpr std::array<std::string_view, 1> columns{"extra"};

std::vector<sagmal::PlannedCase> no_cases(const sagmal::RunOptions& /*options*/,
                                          const sagmal::InputOpener& /*files*/,
                                          const std::filesystem::path& /*cases_dir*/) {
  return {};
}

const sagmal::PartInfo part{"spmv", columns, true, &no_cases};

void nothing(sagmal::WorkerContext& /*context*/) {}

void register_all() {
  using sagmal::Registration;
  using sagmal::VariantEntry;
  static const Registration first{VariantEntry{&part, "main", sagmal::seq_only, &nothing}};
  static const Registration second{VariantEntry{&part, "main", sagmal::seq_only, &nothing}};
}

[[maybe_unused]] const bool registered = (register_all(), true);

}  // namespace
