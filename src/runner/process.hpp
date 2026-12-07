// The process adapter of the supervisor (docs/architecture.md, 13.8;
// ADR-009, points 1, 5 and 7) and the descriptor helpers of the runner
// (13.6, 13.8). Tests give a fake launcher.

#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <streambuf>
#include <string>
#include <string_view>

namespace sagmal {

struct ExitStatus {  // exactly one is set; none at a deadline
  std::optional<int> code;
  std::optional<int> signal;
};

class WorkerProcess {  // adapter (ADR-009, point 5); tests use a fake
 public:
  virtual ~WorkerProcess() = default;
  enum class Event : std::uint8_t { line, end_of_channel, deadline, interrupted };
  // One line of the channel, without its LF (13.6).
  virtual Event read_line(std::string& line, std::chrono::steady_clock::time_point deadline) = 0;
  // SIGTERM to the group, then SIGKILL after the grace time.
  virtual void terminate(std::chrono::nanoseconds grace) = 0;
  // The exit code or the signal. No value in both at the deadline, or
  // earlier after SIGINT or SIGTERM to the supervisor.
  virtual ExitStatus wait(std::chrono::steady_clock::time_point deadline) = 0;
};

class ProcessLauncher {
 public:
  virtual ~ProcessLauncher() = default;
  // args: the arguments after argv[0]. EnvironmentError if the process does
  // not start.
  virtual std::unique_ptr<WorkerProcess> start(std::span<const std::string> args) = 0;
  // True after SIGINT or SIGTERM to the supervisor (ADR-009, point 4). The
  // supervisor asks it between the workers, where no read_line runs.
  [[nodiscard]] virtual bool interrupted() const noexcept = 0;
};

// posix_spawn, one pipe on descriptor 3, a self-pipe for signals (13.6, 13.8).
class PosixLauncher final : public ProcessLauncher {
 public:
  // program: the file of the worker (self_program). Installs the signal
  // handlers of the supervisor.
  explicit PosixLauncher(std::filesystem::path program);
  std::unique_ptr<WorkerProcess> start(std::span<const std::string> args) override;
  [[nodiscard]] bool interrupted() const noexcept override;

 private:
  std::filesystem::path program_;
};

// The file of the worker (ADR-009, point 7): /proc/self/exe on Linux, else
// argv[0] made absolute at the start.
[[nodiscard]] std::filesystem::path self_program(std::string_view argv0);

// The supervisor ignores SIGPIPE. SIGINT and SIGTERM write one byte into a
// self-pipe; read_line then returns `interrupted` (13.8). Idempotent.
void install_supervisor_signals();

// True after SIGINT or SIGTERM to the supervisor.
[[nodiscard]] bool interrupted() noexcept;

// Writes all bytes to the descriptor; false on a failure.
[[nodiscard]] bool write_all(int fd, std::string_view bytes) noexcept;

// Keeps a close-on-exec copy of descriptor 1 for the CSV rows and points
// descriptor 1 to descriptor 2 (13.6, 13.8). Returns the copy, or -1 if
// descriptor 1 is not open.
[[nodiscard]] int keep_stdout() noexcept;

// The worker on Linux: PR_SET_PDEATHSIG with SIGKILL. Returns false if the
// parent ended before (13.8): the worker then exits.
[[nodiscard]] bool watch_parent() noexcept;

// An unbuffered output on a descriptor: each write goes to the descriptor
// at once. A failed write makes the stream bad.
class FdOutputBuffer final : public std::streambuf {
 public:
  explicit FdOutputBuffer(int fd) noexcept;

 protected:
  int_type overflow(int_type ch) override;
  std::streamsize xsputn(const char* data, std::streamsize count) override;
  int sync() override;

 private:
  int fd_;
};

}  // namespace sagmal
