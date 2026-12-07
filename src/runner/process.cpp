// The process adapter of the supervisor (docs/architecture.md, 13.6 and
// 13.8; ADR-009, points 1, 2, 4, 5 and 7).

#include "runner/process.hpp"

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#include "runner/channel.hpp"
#include "sagmal/core/internal/errors.hpp"

extern char** environ;  // NOLINT(readability-redundant-declaration): POSIX

namespace sagmal {

namespace {

// The descriptor of the worker channel (13.6).
constexpr int channel_fd = 3;
// Descriptors below this number stay free for the child (dup2 to 3).
constexpr int first_free_fd = 10;
constexpr std::chrono::milliseconds poll_step{5};
// The environment variable with the process id of the supervisor.
constexpr std::string_view supervisor_variable = "SAGMAL_SUPERVISOR_PID";

volatile std::sig_atomic_t interrupt_flag = 0;  // NOLINT: written by the signal handler
int signal_pipe_read = -1;                      // NOLINT: set once by install_supervisor_signals
int signal_pipe_write = -1;                     // NOLINT: idem

extern "C" void on_interrupt(int /*signal*/) {
  const int saved_errno = errno;  // the interrupted code may read errno next
  interrupt_flag = 1;
  if (signal_pipe_write >= 0) {
    const char byte = 1;
    [[maybe_unused]] const auto n = ::write(signal_pipe_write, &byte, 1);
  }
  errno = saved_errno;
}

int milliseconds_until(std::chrono::steady_clock::time_point deadline) {
  const auto left =
      std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
  return static_cast<int>(std::clamp<std::chrono::milliseconds::rep>(left.count(), 0, 1000));
}

class PosixWorkerProcess final : public WorkerProcess {
 public:
  PosixWorkerProcess(pid_t pid, int read_fd) noexcept : pid_(pid), fd_(read_fd) {}
  PosixWorkerProcess(const PosixWorkerProcess&) = delete;
  PosixWorkerProcess& operator=(const PosixWorkerProcess&) = delete;
  PosixWorkerProcess(PosixWorkerProcess&&) = delete;
  PosixWorkerProcess& operator=(PosixWorkerProcess&&) = delete;

  ~PosixWorkerProcess() override {
    if (!status_.has_value()) {
      ::kill(-pid_, SIGKILL);
      int raw = 0;
      while (::waitpid(pid_, &raw, 0) < 0 && errno == EINTR) {
      }
    }
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

  Event read_line(std::string& line, std::chrono::steady_clock::time_point deadline) override {
    while (true) {
      if (interrupted()) {
        return Event::interrupted;
      }
      if (auto next = buffer_.next_line()) {
        line = std::move(*next);
        return Event::line;
      }
      if (eof_) {
        return Event::end_of_channel;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        return Event::deadline;
      }
      poll_channel(deadline);
    }
  }

  void terminate(std::chrono::nanoseconds grace) override {
    if (status_.has_value()) {
      return;
    }
    ::kill(-pid_, SIGTERM);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(grace);
    if (wait_until(deadline, false).code.has_value() || status_.has_value()) {
      return;
    }
    ::kill(-pid_, SIGKILL);
    reap(true);
  }

  // Returns early, without a status, on SIGINT or SIGTERM to the supervisor.
  ExitStatus wait(std::chrono::steady_clock::time_point deadline) override {
    return wait_until(deadline, true);
  }

 private:
  // terminate gives the worker its grace time also after an interrupt.
  ExitStatus wait_until(std::chrono::steady_clock::time_point deadline, bool stop_on_interrupt) {
    while (!status_.has_value()) {
      reap(false);
      if (status_.has_value() || (stop_on_interrupt && interrupted()) ||
          std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::sleep_for(poll_step);
    }
    return status_.value_or(ExitStatus{});
  }

  // Waits until the channel or the signal pipe has data or the deadline
  // comes, and reads the data of the channel into the buffer.
  void poll_channel(std::chrono::steady_clock::time_point deadline) {
    std::array<pollfd, 2> fds{pollfd{fd_, POLLIN, 0}, pollfd{signal_pipe_read, POLLIN, 0}};
    const nfds_t count = signal_pipe_read >= 0 ? 2 : 1;
    const int ready = ::poll(fds.data(), count, milliseconds_until(deadline));
    if (ready < 0) {
      if (errno != EINTR) {
        eof_ = true;  // the channel cannot be read: the worker is a crash
      }
      return;
    }
    if (count == 2 && (fds[1].revents & POLLIN) != 0) {
      std::array<char, 64> drain{};
      [[maybe_unused]] const auto n = ::read(signal_pipe_read, drain.data(), drain.size());
    }
    if ((fds[0].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
      std::array<char, 65536> chunk{};
      const auto n = ::read(fd_, chunk.data(), chunk.size());
      if (n > 0) {
        buffer_.append(std::string_view(chunk.data(), static_cast<std::size_t>(n)));
      } else if (n == 0 || errno != EINTR) {
        eof_ = true;  // a last line without LF is discarded (13.6)
      }
    }
  }

  void reap(bool block) {
    int raw = 0;
    pid_t done = 0;
    do {
      done = ::waitpid(pid_, &raw, block ? 0 : WNOHANG);
    } while (done < 0 && errno == EINTR);
    if (done == pid_) {
      ExitStatus status;
      if (WIFEXITED(raw)) {
        status.code = WEXITSTATUS(raw);
      } else if (WIFSIGNALED(raw)) {
        status.signal = WTERMSIG(raw);
      }
      status_ = status;
    } else if (done < 0) {
      status_ = ExitStatus{std::nullopt, SIGKILL};  // the child is gone; no status is left
    }
  }

  pid_t pid_;
  int fd_;
  LineBuffer buffer_;
  bool eof_ = false;
  std::optional<ExitStatus> status_;
};

class SpawnAttributes {
 public:
  SpawnAttributes() {
    if (::posix_spawnattr_init(&attr_) != 0 || ::posix_spawn_file_actions_init(&actions_) != 0) {
      throw EnvironmentError("cannot start the worker process");
    }
  }
  SpawnAttributes(const SpawnAttributes&) = delete;
  SpawnAttributes& operator=(const SpawnAttributes&) = delete;
  SpawnAttributes(SpawnAttributes&&) = delete;
  SpawnAttributes& operator=(SpawnAttributes&&) = delete;
  ~SpawnAttributes() {
    ::posix_spawn_file_actions_destroy(&actions_);
    ::posix_spawnattr_destroy(&attr_);
  }
  posix_spawnattr_t attr_{};
  posix_spawn_file_actions_t actions_{};
};

class Pipe {
 public:
  Pipe() {
    std::array<int, 2> fds{-1, -1};
    if (::pipe(fds.data()) != 0) {
      throw EnvironmentError("cannot make the channel of the worker");
    }
    read_ = move_up(fds[0]);
    write_ = move_up(fds[1]);
  }
  Pipe(const Pipe&) = delete;
  Pipe& operator=(const Pipe&) = delete;
  Pipe(Pipe&&) = delete;
  Pipe& operator=(Pipe&&) = delete;
  ~Pipe() {
    close_read();
    close_write();
  }
  int release_read() noexcept { return std::exchange(read_, -1); }
  void close_read() noexcept {
    if (read_ >= 0) {
      ::close(std::exchange(read_, -1));
    }
  }
  void close_write() noexcept {
    if (write_ >= 0) {
      ::close(std::exchange(write_, -1));
    }
  }
  [[nodiscard]] int write_end() const noexcept { return write_; }

 private:
  // A close-on-exec copy at or above first_free_fd, so dup2 to descriptor
  // 3 in the child always makes a new descriptor without close-on-exec.
  static int move_up(int fd) {
    const int moved = ::fcntl(fd, F_DUPFD_CLOEXEC, first_free_fd);
    ::close(fd);
    if (moved < 0) {
      throw EnvironmentError("cannot make the channel of the worker");
    }
    return moved;
  }

  int read_ = -1;
  int write_ = -1;
};

// The child closes each descriptor from `first` upwards. glibc 2.34 and
// newer (the course image has 2.35) do it in posix_spawn; else the
// supervisor marks its descriptors close-on-exec.
bool close_from(posix_spawn_file_actions_t& actions, int first) {
#if defined(__GLIBC__) && ((__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
  return ::posix_spawn_file_actions_addclosefrom_np(&actions, first) == 0;
#else
  (void)actions;
  constexpr long max_fd = 65536;
  const long limit = std::min(::sysconf(_SC_OPEN_MAX), max_fd);
  for (int fd = first; fd < limit; ++fd) {
    const int flags = ::fcntl(fd, F_GETFD);
    if (flags >= 0 && (flags & FD_CLOEXEC) == 0) {
      ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    }
  }
  return true;
#endif
}

}  // namespace

PosixLauncher::PosixLauncher(std::filesystem::path program) : program_(std::move(program)) {
  install_supervisor_signals();
}

std::unique_ptr<WorkerProcess> PosixLauncher::start(std::span<const std::string> args) {
  Pipe channel;
  SpawnAttributes spawn;
  sigset_t defaults;
  sigset_t empty;
  sigemptyset(&defaults);
  sigaddset(&defaults, SIGINT);
  sigaddset(&defaults, SIGTERM);
  sigaddset(&defaults, SIGPIPE);
  sigemptyset(&empty);
  const auto flags =
      static_cast<short>(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK);
  bool ok = ::posix_spawnattr_setflags(&spawn.attr_, flags) == 0 &&
            ::posix_spawnattr_setpgroup(&spawn.attr_, 0) == 0 &&
            ::posix_spawnattr_setsigdefault(&spawn.attr_, &defaults) == 0 &&
            ::posix_spawnattr_setsigmask(&spawn.attr_, &empty) == 0;
  // Descriptor 0 is /dev/null, 1 a copy of 2, 3 the write end (13.6). The
  // worker gets no other descriptor of the supervisor, for example not the
  // CSV file of --csv.
  ok = ok &&
       ::posix_spawn_file_actions_addopen(&spawn.actions_, 0, "/dev/null", O_RDONLY, 0) == 0 &&
       ::posix_spawn_file_actions_adddup2(&spawn.actions_, 2, 1) == 0 &&
       ::posix_spawn_file_actions_adddup2(&spawn.actions_, channel.write_end(), channel_fd) == 0 &&
       close_from(spawn.actions_, channel_fd + 1);
  if (!ok) {
    throw EnvironmentError("cannot start the worker process");
  }
  const std::string program = program_.string();
  std::vector<std::string> storage;
  storage.reserve(args.size() + 1);
  storage.push_back(program);
  storage.insert(storage.end(), args.begin(), args.end());
  std::vector<char*> argv;
  argv.reserve(storage.size() + 1);
  for (std::string& arg : storage) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);
  // The worker compares its parent with this process (watch_parent).
  std::string parent = std::string(supervisor_variable) + "=" + std::to_string(::getpid());
  std::vector<char*> envp;
  for (char** e = environ; e != nullptr && *e != nullptr; ++e) {
    if (std::string_view(*e).substr(0, supervisor_variable.size() + 1) !=
        std::string(supervisor_variable) + "=") {
      envp.push_back(*e);
    }
  }
  envp.push_back(parent.data());
  envp.push_back(nullptr);
  pid_t pid = 0;
  if (::posix_spawn(&pid, program.c_str(), &spawn.actions_, &spawn.attr_, argv.data(),
                    envp.data()) != 0) {
    throw EnvironmentError("cannot start the worker process");
  }
  channel.close_write();  // the end of the channel comes when the worker ends
  return std::make_unique<PosixWorkerProcess>(pid, channel.release_read());
}

std::filesystem::path self_program(std::string_view argv0) {
#ifdef __linux__
  (void)argv0;
  return "/proc/self/exe";
#else
  std::error_code error;
  auto path = std::filesystem::absolute(std::filesystem::path(argv0), error);
  return error ? std::filesystem::path(argv0) : path;
#endif
}

void install_supervisor_signals() {
  if (signal_pipe_read >= 0) {
    return;
  }
  std::array<int, 2> fds{-1, -1};
  if (::pipe(fds.data()) == 0) {
    for (const int fd : fds) {
      ::fcntl(fd, F_SETFD, FD_CLOEXEC);
      ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) | O_NONBLOCK);
    }
    signal_pipe_read = fds[0];
    signal_pipe_write = fds[1];
  }
  struct sigaction action {};
  action.sa_handler = on_interrupt;  // NOLINT(cppcoreguidelines-pro-type-union-access)
  sigemptyset(&action.sa_mask);
  action.sa_flags = SA_RESTART;
  ::sigaction(SIGINT, &action, nullptr);
  ::sigaction(SIGTERM, &action, nullptr);
  struct sigaction ignore {};
  ignore.sa_handler = SIG_IGN;  // NOLINT(cppcoreguidelines-pro-type-union-access)
  sigemptyset(&ignore.sa_mask);
  ::sigaction(SIGPIPE, &ignore, nullptr);
}

bool interrupted() noexcept { return interrupt_flag != 0; }

bool PosixLauncher::interrupted() const noexcept { return sagmal::interrupted(); }

bool write_all(int fd, std::string_view bytes) noexcept {
  while (!bytes.empty()) {
    const auto n = ::write(fd, bytes.data(), bytes.size());
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    bytes.remove_prefix(static_cast<std::size_t>(n));
  }
  return true;
}

int keep_stdout() noexcept {
  const int kept = ::fcntl(1, F_DUPFD_CLOEXEC, first_free_fd);
  if (kept < 0) {
    return -1;
  }
  if (::dup2(2, 1) < 0) {
    ::close(kept);
    return -1;
  }
  return kept;
}

bool watch_parent() noexcept {
#ifdef __linux__
  if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) {
    return true;
  }
#endif
  // A worker that the supervisor started: its parent must still be the
  // supervisor, else the supervisor ended before the prctl call.
  // NOLINTNEXTLINE(concurrency-mt-unsafe): the worker calls it at its start, before any thread.
  const char* expected = std::getenv(std::string(supervisor_variable).c_str());
  if (expected == nullptr) {
    return true;
  }
  return std::string_view(expected) == std::to_string(::getppid());
}

FdOutputBuffer::FdOutputBuffer(int fd) noexcept : fd_(fd) {}

FdOutputBuffer::int_type FdOutputBuffer::overflow(int_type ch) {
  if (traits_type::eq_int_type(ch, traits_type::eof())) {
    return traits_type::not_eof(ch);
  }
  const char c = traits_type::to_char_type(ch);
  return write_all(fd_, std::string_view(&c, 1)) ? ch : traits_type::eof();
}

std::streamsize FdOutputBuffer::xsputn(const char* data, std::streamsize count) {
  if (count <= 0) {
    return 0;
  }
  return write_all(fd_, std::string_view(data, static_cast<std::size_t>(count))) ? count : 0;
}

int FdOutputBuffer::sync() { return 0; }

}  // namespace sagmal
