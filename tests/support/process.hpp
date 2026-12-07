// Starts a program as a process for the integration and contract tests of
// the runner (docs/architecture.md, 13.8). The standard output and the
// standard error go to two files.

#pragma once

#include <sys/types.h>

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace sagmal::testing {

struct ProcessResult {
  int code = -1;  // the exit code, or 128 + the signal number
  std::string out;
  std::string err;
};

// Starts `program` with `args`; stdout goes to out_file, stderr to err_file.
// A failure of posix_spawn fails the current test.
[[nodiscard]] pid_t start_program(const std::filesystem::path& program,
                                  const std::vector<std::string>& args,
                                  const std::filesystem::path& out_file,
                                  const std::filesystem::path& err_file);

// Waits for the process and reads the two files.
[[nodiscard]] ProcessResult finish_program(pid_t pid, const std::filesystem::path& out_file,
                                           const std::filesystem::path& err_file);

// start_program, then finish_program, with the files out.txt and err.txt in
// `folder`.
[[nodiscard]] ProcessResult run_program(const std::filesystem::path& program,
                                        const std::vector<std::string>& args,
                                        const std::filesystem::path& folder);

// The number of places where `part` occurs in `text`.
[[nodiscard]] std::size_t count_text(std::string_view text, std::string_view part);

}  // namespace sagmal::testing
