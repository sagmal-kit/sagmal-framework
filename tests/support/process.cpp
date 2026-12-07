#include "support/process.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>

#include "support/temp_dir.hpp"

extern char** environ;  // NOLINT(readability-redundant-declaration): POSIX

namespace sagmal::testing {

pid_t start_program(const std::filesystem::path& program, const std::vector<std::string>& args,
                    const std::filesystem::path& out_file, const std::filesystem::path& err_file) {
  std::vector<std::string> storage{program.string()};
  storage.insert(storage.end(), args.begin(), args.end());
  std::vector<char*> argv;
  argv.reserve(storage.size() + 1);
  for (std::string& a : storage) {
    argv.push_back(a.data());
  }
  argv.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, 1, out_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC,
                                   0644);
  posix_spawn_file_actions_addopen(&actions, 2, err_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC,
                                   0644);
  pid_t pid = 0;
  const int rc = posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  EXPECT_EQ(rc, 0) << "cannot start " << program.filename();
  return pid;
}

ProcessResult finish_program(pid_t pid, const std::filesystem::path& out_file,
                             const std::filesystem::path& err_file) {
  int raw = 0;
  while (waitpid(pid, &raw, 0) < 0) {
    if (errno != EINTR) {
      ADD_FAILURE() << "waitpid failed";
      return {};
    }
  }
  ProcessResult r;
  r.code = WIFEXITED(raw) ? WEXITSTATUS(raw) : 128 + WTERMSIG(raw);
  r.out = TempDir::read_file(out_file);
  r.err = TempDir::read_file(err_file);
  return r;
}

ProcessResult run_program(const std::filesystem::path& program,
                          const std::vector<std::string>& args,
                          const std::filesystem::path& folder) {
  const std::filesystem::path out_file = folder / "out.txt";
  const std::filesystem::path err_file = folder / "err.txt";
  return finish_program(start_program(program, args, out_file, err_file), out_file, err_file);
}

std::size_t count_text(std::string_view text, std::string_view part) {
  std::size_t n = 0;
  for (auto at = text.find(part); at != std::string_view::npos; at = text.find(part, at + 1)) {
    ++n;
  }
  return n;
}

}  // namespace sagmal::testing
