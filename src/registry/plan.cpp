// The run plan and the selection of cases (docs/architecture.md, 13.3 and
// 13.22).

#include "sagmal/registry/internal/plan.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal {

bool forms_include(Forms forms, Mode mode) noexcept {
  return (mode == Mode::seq && has_seq(forms)) || (mode == Mode::kokkos && has_kokkos(forms));
}

std::vector<PlannedRun> plan_runs(std::span<const PlannedCase> cases, int repetitions, Mode mode) {
  if (repetitions < 1) {
    throw std::invalid_argument("plan_runs: " + std::to_string(repetitions) + " repetitions");
  }
  if (mode != Mode::seq && mode != Mode::kokkos) {
    throw std::invalid_argument("plan_runs: the mode of a plan is seq or kokkos");
  }
  std::vector<PlannedRun> plan;
  plan.reserve(cases.size() * static_cast<std::size_t>(repetitions));
  for (const PlannedCase& the_case : cases) {
    if (!forms_include(the_case.forms, mode)) {
      continue;
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
      plan.push_back(PlannedRun{plan.size(), &the_case, repetition});
    }
  }
  return plan;
}

bool case_key_selects(std::string_view selector, std::string_view key) noexcept {
  if (key.size() < selector.size() || key.substr(0, selector.size()) != selector) {
    return false;
  }
  return key.size() == selector.size() || key[selector.size()] == '/';
}

std::vector<PlannedCase> select_cases(std::vector<PlannedCase> cases,
                                      const std::optional<std::string>& selector) {
  if (!selector.has_value()) {
    return cases;
  }
  std::vector<PlannedCase> selected;
  std::vector<std::string> first_parts;  // for the message, in case order
  for (PlannedCase& the_case : cases) {
    const std::string first = the_case.key.substr(0, the_case.key.find('/'));
    if (std::find(first_parts.begin(), first_parts.end(), first) == first_parts.end()) {
      first_parts.push_back(first);
    }
    if (case_key_selects(*selector, the_case.key)) {
      selected.push_back(std::move(the_case));
    }
  }
  if (selected.empty()) {
    std::string message = "--case '" + text::ascii_only(*selector) + "' selects no case";
    if (first_parts.empty()) {
      message += "; this call has no cases";
    } else {
      message += "; the keys start with:";
      for (std::size_t k = 0; k < first_parts.size(); ++k) {
        message += (k == 0 ? " " : ", ") + first_parts[k];
      }
    }
    throw UsageError(message);
  }
  return selected;
}

}  // namespace sagmal
