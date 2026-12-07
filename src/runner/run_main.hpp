// The function that main calls (docs/architecture.md, 13.8 and 13.9). Each
// runner program compiles src/runner/main.cpp, which only calls run_main.

#pragma once

#include <filesystem>

namespace sagmal {

// Parses the options and runs the supervisor, the worker, --help, --version
// or --list. Returns the exit code (rules/layer-0/terminal-output.md).
// cases_dir is the folder of the small kernel cases (13.20).
[[nodiscard]] int run_main(int argc, char** argv, const std::filesystem::path& cases_dir);

}  // namespace sagmal
