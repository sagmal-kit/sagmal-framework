// The log of the framework with the markers and the summary at the end
// (rules/layer-0/terminal-output.md; docs/architecture.md, 13.10).

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace sagmal {

enum class Marker : std::uint8_t { ok, fail, warn, info, skip };

// "[OK]", "[FAIL]", "[WARN]", "[INFO]" or "[SKIP]".
[[nodiscard]] std::string_view marker_text(Marker marker) noexcept;

// The numbers of the last two lines of the summary (docs/architecture.md,
// 13.10): "Runs: 30 total, 20 passed, 8 failed, 2 skipped" and
// "Duration: 12 s".
struct RunTotals {
  std::int64_t total = 0;
  std::int64_t passed = 0;
  std::int64_t failed = 0;
  std::int64_t skipped = 0;
  std::chrono::nanoseconds duration{0};
};

// Writes lines with a marker to one stream. It keeps the warnings and the
// errors for the summary. It is not thread-safe: framework code runs on one
// host thread.
class Log {
 public:
  // Gets each [WARN] and [FAIL] line in place of the stream (13.10: the
  // worker sends them through its channel). An exception of the function
  // reaches the caller of the log.
  using Forward = std::function<void(Marker, std::string_view)>;

  // main gives std::cerr; tests give an std::ostringstream.
  explicit Log(std::ostream& err);
  Log(std::ostream& err, Forward forward);

  // Sets or clears (an empty function) the forward function.
  void set_forward(Forward forward);

  void info(std::string_view message);
  void ok(std::string_view message);
  void skip(std::string_view message);
  // Prints the line now and keeps the message for the summary.
  void warn(std::string_view message);
  // Prints the line now and keeps the message for the summary.
  void fail(std::string_view message);
  // As warn and fail, but only if the log does not keep the exact text yet.
  // Each worker reads the graph again, so the supervisor shows each
  // forwarded line once (13.10).
  void warn_once(std::string_view message);
  void fail_once(std::string_view message);
  // Prints one line with the marker and keeps nothing. For a line that the
  // summary shows in another form, for example the first failed run of a
  // case (13.10).
  void print(Marker marker, std::string_view message);
  // Keeps a warning (Marker::warn) or an error (Marker::fail) for the
  // summary without a print. std::invalid_argument for another marker.
  void keep(Marker marker, std::string_view message);

  [[nodiscard]] const std::vector<std::string>& warnings() const noexcept;
  [[nodiscard]] const std::vector<std::string>& errors() const noexcept;
  // The stream failed: no channel is left for messages.
  [[nodiscard]] bool output_failed() const noexcept;
  // Prints the summary block.
  void print_summary(std::ostream& out) const;
  // Prints the summary block, then the lines "Runs: ..." and "Duration: ..."
  // (13.10). The duration is in whole seconds, rounded.
  void print_summary(std::ostream& out, const RunTotals& totals) const;
  // 1 with errors or a failed output, else 0.
  [[nodiscard]] int exit_code() const noexcept;

 private:
  void write(Marker marker, std::string_view message);
  void print_blocks(std::ostream& out) const;

  std::ostream* err_;
  Forward forward_;
  std::vector<std::string> warnings_;
  std::vector<std::string> errors_;
  bool output_failed_ = false;
};

}  // namespace sagmal
