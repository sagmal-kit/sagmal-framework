// The repeat line of a failed run (docs/architecture.md, 13.11).

#include "runner/repeat.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "runner/options_parser.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal {

std::string repeat_arguments(const RunOptions& options, std::string_view variant, Mode mode,
                             const PlannedCase& the_case, std::string_view program,
                             bool with_case) {
  RunOptions o = options;
  o.variants = {std::string(variant)};
  o.mode = mode;
  if (mode == Mode::seq) {  // --backend and --threads apply to Kokkos only
    o.backend = defaults::backend;
    o.threads.reset();
  }
  o.case_key = with_case ? std::optional<std::string>(the_case.key) : std::nullopt;
  o.csv.reset();
  o.result_dir.reset();
  o.timeout_s = defaults::timeout_s;
  o.worker = false;
  o.channel.reset();
  // Logs contain no paths (13.11; D23 of step 6).
  if (o.graph.has_value()) {
    if (o.graph->kind == SourceKind::file) {
      o.graph->file = display_name(o.graph->file);
    }
  }
  if (o.reference.has_value()) {
    o.reference = display_name(*o.reference);
  }

  std::string line = display_name(std::filesystem::path(program));
  bool seed_shown = false;
  for (const std::string& arg : runner::to_arguments(o)) {
    const auto eq = arg.find('=');
    const std::string name = arg.substr(0, eq);
    line += ' ';
    line += name;
    if (eq != std::string::npos) {
      line += ' ';
      line += arg.substr(eq + 1);
    }
    seed_shown = seed_shown || name == "--seed";
  }
  if (o.graph.has_value() && !seed_shown) {
    line += " --seed ";
    line += text::format_uint(o.seed);
  }
  return line;
}

}  // namespace sagmal
