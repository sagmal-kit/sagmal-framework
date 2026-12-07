// The failed cases, the summary and the exit code (docs/architecture.md,
// 13.10).

#include "runner/summary.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>

#include "runner/repeat.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/verdict.hpp"

namespace sagmal {

std::string case_label(std::string_view part, std::string_view variant, Mode mode, Backend backend,
                       std::string_view key) {
  std::string label(part);
  label += ' ';
  label += variant;
  label += ' ';
  label += mode_name(mode);
  if (mode == Mode::kokkos) {
    label += ' ';
    label += backend_name(backend);
  }
  label += ' ';
  label += key;
  return label;
}

RunSummary::RunSummary(Log& log, RunOptions options, std::string program, bool with_case)
    : log_(&log),
      options_(std::move(options)),
      program_(std::move(program)),
      with_case_(with_case) {}

void RunSummary::add(const RowVerdict& row) {
  ++totals_.total;
  switch (row.status) {
    case Status::ok:
      ++totals_.passed;
      return;
    case Status::skip: {
      ++totals_.skipped;
      const std::string reason(row.message);
      const auto it = std::find_if(skips_.begin(), skips_.end(),
                                   [&reason](const auto& s) { return s.first == reason; });
      if (it == skips_.end()) {
        skips_.emplace_back(reason, 1);
      } else {
        ++it->second;
      }
      return;
    }
    case Status::fail:
      ++totals_.failed;
      break;
  }
  const std::string_view key = row.the_case != nullptr ? row.the_case->key : std::string_view{};
  std::string label = case_label(options_.part, row.variant, row.mode, row.backend, key);
  const std::string message(row.message);
  const auto group = std::find_if(groups_.begin(), groups_.end(), [&](const Group& g) {
    return g.label == label && g.message == message;
  });
  if (group == groups_.end()) {
    groups_.push_back(Group{label, message, 1});
  } else {
    ++group->repetitions;
  }
  if (std::find(shown_cases_.begin(), shown_cases_.end(), label) != shown_cases_.end()) {
    return;
  }
  shown_cases_.push_back(label);
  if (shown_pairs_ >= static_cast<std::size_t>(limits::max_failed_cases_shown)) {
    if (!more_printed_) {
      log_->info("more failed cases are in the CSV rows");
      more_printed_ = true;
    }
    return;
  }
  ++shown_pairs_;
  log_->print(Marker::fail, label + ": " + message);
  if (row.the_case != nullptr) {
    log_->info("repeat: " + repeat_arguments(options_, row.variant, row.mode, *row.the_case,
                                             program_, with_case_));
  }
}

void RunSummary::print(std::ostream& out, std::chrono::nanoseconds duration) {
  const auto shown = static_cast<std::size_t>(limits::max_failed_cases_shown);
  for (std::size_t i = 0; i < groups_.size() && i < shown; ++i) {
    const Group& g = groups_[i];
    std::string line = g.label + ": " + g.message;
    line += g.repetitions == 1 ? " (1 repetition)"
                               : " (" + text::format_int(g.repetitions) + " repetitions)";
    log_->keep(Marker::fail, line);
  }
  if (groups_.size() > shown) {
    log_->keep(Marker::fail,
               "... and " + text::format_int(static_cast<std::int64_t>(groups_.size() - shown)) +
                   " more failed cases (see the CSV rows)");
  }
  for (const auto& [reason, count] : skips_) {
    log_->keep(Marker::warn, text::format_int(count) + (count == 1 ? " run" : " runs") +
                                 " got skip: " + reason + "; a skipped run is not a passed run");
  }
  totals_.duration = duration;
  log_->print_summary(out, totals_);
}

const RunTotals& RunSummary::totals() const noexcept { return totals_; }

}  // namespace sagmal
