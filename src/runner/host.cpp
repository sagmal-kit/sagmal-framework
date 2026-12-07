// Facts of the host (docs/architecture.md, 13.7 and 13.8).

#include "runner/host.hpp"

#include <charconv>
#include <csignal>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <istream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal {

namespace {

std::string_view trim(std::string_view text) {
  const auto first = text.find_first_not_of(" \t");
  if (first == std::string_view::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t\r");
  return text.substr(first, last - first + 1);
}

std::string_view signal_name(int signal) {
  switch (signal) {
    case SIGSEGV:
      return "SIGSEGV";
    case SIGABRT:
      return "SIGABRT";
    case SIGKILL:
      return "SIGKILL";
    case SIGTERM:
      return "SIGTERM";
    case SIGINT:
      return "SIGINT";
    case SIGBUS:
      return "SIGBUS";
    case SIGFPE:
      return "SIGFPE";
    case SIGILL:
      return "SIGILL";
    case SIGPIPE:
      return "SIGPIPE";
    case SIGTRAP:
      return "SIGTRAP";
    case SIGSYS:
      return "SIGSYS";
    case SIGXCPU:
      return "SIGXCPU";
    default:
      return {};
  }
}

}  // namespace

std::string cpu_model(const InputOpener& files) {
  const std::filesystem::path file{"/proc/cpuinfo"};
  try {
    if (!files.exists(file)) {
      return "unknown";
    }
    const auto in = files.open(file);
    std::string line;
    while (std::getline(*in, line)) {
      const std::string_view view{line};
      const auto colon = view.find(':');
      if (colon != std::string_view::npos && trim(view.substr(0, colon)) == "model name") {
        const std::string_view value = trim(view.substr(colon + 1));
        if (!value.empty()) {
          return text::ascii_only(value);
        }
      }
    }
  } catch (const std::exception&) {  // the column is informative only
    return "unknown";
  }
  return "unknown";
}

std::optional<int> cpu_share(const InputOpener& files) {
  const std::filesystem::path file{"/sys/fs/cgroup/cpu.max"};
  try {
    if (!files.exists(file)) {
      return std::nullopt;
    }
    const auto in = files.open(file);
    std::string quota_text;
    std::string period_text;
    if (!(*in >> quota_text >> period_text)) {
      return std::nullopt;
    }
    std::int64_t quota = 0;
    std::int64_t period = 0;
    const auto read = [](const std::string& text, std::int64_t& value) {
      const char* end = text.data() + text.size();
      const auto [ptr, error] = std::from_chars(text.data(), end, value);
      return error == std::errc{} && ptr == end && value > 0;
    };
    // "max" is no limit; it fails the number check, as a broken file does.
    if (!read(quota_text, quota) || !read(period_text, period)) {
      return std::nullopt;
    }
    const std::int64_t share = (quota + period - 1) / period;
    constexpr std::int64_t largest = 1 << 20;
    return static_cast<int>(share < largest ? share : largest);
  } catch (const std::exception&) {  // the limit is a default only
    return std::nullopt;
  }
}

std::optional<int> start_threads(std::optional<int> requested, bool omp_num_threads_set,
                                 std::optional<int> share, unsigned logical_cpus) {
  if (requested.has_value()) {
    return requested;
  }
  if (omp_num_threads_set || !share.has_value()) {
    return std::nullopt;
  }
  if (logical_cpus > 0 && static_cast<unsigned>(*share) >= logical_cpus) {
    return std::nullopt;
  }
  return share;
}

unsigned usable_cpus(unsigned logical_cpus, std::optional<int> share) {
  if (!share.has_value()) {
    return logical_cpus;
  }
  const auto limit = static_cast<unsigned>(*share);
  if (logical_cpus == 0 || limit < logical_cpus) {
    return limit;
  }
  return logical_cpus;
}

std::string signal_text(int signal) {
  std::string out = "signal " + text::format_int(signal);
  const std::string_view name = signal_name(signal);
  if (!name.empty()) {
    out += " (";
    out += name;
    out += ')';
  }
  return out;
}

}  // namespace sagmal
