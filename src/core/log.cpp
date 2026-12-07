#include "sagmal/core/internal/log.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ios>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/text.hpp"

namespace sagmal {

namespace {

constexpr std::array<std::string_view, 5> marker_texts{"[OK]", "[FAIL]", "[WARN]", "[INFO]",
                                                       "[SKIP]"};

// Prints the lines of one part of the summary.
void print_part(std::ostream& out, std::string_view title, Marker marker,
                const std::vector<std::string>& messages) {
  if (messages.empty()) {
    return;
  }
  out << '\n' << title << " (" << messages.size() << "):\n";
  for (const auto& message : messages) {
    out << "  " << marker_text(marker) << ' ' << text::ascii_only(message) << '\n';
  }
}

}  // namespace

std::string_view marker_text(Marker marker) noexcept {
  return marker_texts[static_cast<std::size_t>(marker)];
}

Log::Log(std::ostream& err) : err_(&err) {}

Log::Log(std::ostream& err, Forward forward) : err_(&err), forward_(std::move(forward)) {}

void Log::set_forward(Forward forward) { forward_ = std::move(forward); }

void Log::info(std::string_view message) { write(Marker::info, message); }

void Log::ok(std::string_view message) { write(Marker::ok, message); }

void Log::skip(std::string_view message) { write(Marker::skip, message); }

void Log::warn(std::string_view message) {
  write(Marker::warn, message);
  warnings_.emplace_back(message);
}

void Log::fail(std::string_view message) {
  write(Marker::fail, message);
  errors_.emplace_back(message);
}

void Log::warn_once(std::string_view message) {
  if (std::find(warnings_.begin(), warnings_.end(), message) == warnings_.end()) {
    warn(message);
  }
}

void Log::fail_once(std::string_view message) {
  if (std::find(errors_.begin(), errors_.end(), message) == errors_.end()) {
    fail(message);
  }
}

void Log::print(Marker marker, std::string_view message) { write(marker, message); }

void Log::keep(Marker marker, std::string_view message) {
  if (marker == Marker::warn) {
    warnings_.emplace_back(message);
  } else if (marker == Marker::fail) {
    errors_.emplace_back(message);
  } else {
    throw std::invalid_argument("Log::keep: the summary keeps only warnings and errors");
  }
}

const std::vector<std::string>& Log::warnings() const noexcept { return warnings_; }

const std::vector<std::string>& Log::errors() const noexcept { return errors_; }

bool Log::output_failed() const noexcept { return output_failed_; }

void Log::print_blocks(std::ostream& out) const {
  out << "\n=== EXECUTION SUMMARY ===\n";
  print_part(out, "Warnings", Marker::warn, warnings_);
  print_part(out, "Errors", Marker::fail, errors_);
  if (warnings_.empty() && errors_.empty()) {
    out << '\n' << marker_text(Marker::ok) << " No warnings or errors\n";
  }
}

void Log::print_summary(std::ostream& out) const {
  print_blocks(out);
  out.flush();
}

void Log::print_summary(std::ostream& out, const RunTotals& totals) const {
  print_blocks(out);
  // Whole seconds, rounded (docs/architecture.md, 13.10).
  const auto seconds = std::chrono::round<std::chrono::seconds>(totals.duration).count();
  out << "\nRuns: " << text::format_int(totals.total) << " total, "
      << text::format_int(totals.passed) << " passed, " << text::format_int(totals.failed)
      << " failed, " << text::format_int(totals.skipped) << " skipped\n"
      << "Duration: " << text::format_int(static_cast<std::int64_t>(seconds)) << " s\n";
  out.flush();
}

int Log::exit_code() const noexcept { return errors_.empty() && !output_failed_ ? 0 : 1; }

void Log::write(Marker marker, std::string_view message) {
  if (forward_ && (marker == Marker::warn || marker == Marker::fail)) {
    forward_(marker, message);
    return;
  }
  // One string and one write, so that a line is never split.
  std::string line(marker_text(marker));
  line += ' ';
  line += text::ascii_only(message);
  line += '\n';
  try {
    err_->write(line.data(), static_cast<std::streamsize>(line.size()));
    err_->flush();
  } catch (const std::ios_base::failure&) {
    // The stream throws only if its user asked for exceptions. No channel
    // is left for a message, so the log keeps only the flag.
    output_failed_ = true;
  }
  if (!*err_) {
    output_failed_ = true;
  }
}

}  // namespace sagmal
