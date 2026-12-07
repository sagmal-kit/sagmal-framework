// The parser of the runner options, the help text and the inverse of the
// parser (docs/architecture.md, section 3).

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/options.hpp"

namespace sagmal::runner {

enum class Action : std::uint8_t { run, help, version, list };

struct CommandLine {
  Action action = Action::run;
  RunOptions options;
};

// Parses the arguments without argv[0]. Throws UsageError.
[[nodiscard]] CommandLine parse_command_line(std::span<const std::string_view> args);
// The arguments that give `options` again: parse(to_arguments(o)) == o.
[[nodiscard]] std::vector<std::string> to_arguments(const RunOptions& options);
// The help text, from the option table, defaults:: and generator_list().
[[nodiscard]] std::string help_text();

}  // namespace sagmal::runner
