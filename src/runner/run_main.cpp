// The function that main calls (docs/architecture.md, 13.8 and 13.9).

#include "runner/run_main.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "runner/options_parser.hpp"
#include "runner/process.hpp"
#include "runner/sinks.hpp"
#include "runner/supervisor.hpp"
#include "runner/worker.hpp"
#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/registry.hpp"

namespace sagmal {

namespace {

// The text of --list (DC 20): one line "<part> <variant> <forms>" for each
// registered variant, in registration order.
std::string list_text(const Registry& registry) {
  std::string out;
  for (const VariantEntry& entry : registry.entries()) {
    out += std::string(entry.part->name) + " " + std::string(entry.variant) + " " +
           std::string(forms_name(entry.forms)) + "\n";
  }
  return out;
}

// The parts and variants of this program after the help text.
std::string program_text(const Registry& registry) {
  std::string out = "\nVariants of this program (part variant forms):\n";
  if (registry.entries().empty()) {
    return out + "  none\n";
  }
  for (const VariantEntry& entry : registry.entries()) {
    out += "  " + std::string(entry.part->name) + " " + std::string(entry.variant) + " " +
           std::string(forms_name(entry.forms)) + "\n";
  }
  return out;
}

int run_worker(const RunOptions& options, const std::filesystem::path& cases_dir, std::ostream& out,
               Log& log, std::string_view program) {
  const FileSystemOpener files{};
  const SteadyClock clock{};
  const StandardGraphReader graphs(files, log);
  const FileReferenceDataReader references(files);
  FileSystemResultFiles result_files;
  const BuildInfo& build = build_info();
  if (options.channel.has_value()) {
    if (!watch_parent()) {
      return 1;  // the supervisor ended before this worker started
    }
    const int fd = *options.channel;
    ChannelSink sink([fd](std::string_view bytes) { return write_all(fd, bytes); });
    // [WARN] and [FAIL] lines go through the channel (13.10).
    log.set_forward([&sink](Marker marker, std::string_view message) {
      if (marker == Marker::warn) {
        sink.warning(message);
      } else {
        sink.error(message);
      }
    });
    Worker worker(registry(), graphs, references, files, result_files, clock, log, sink, build,
                  cases_dir);
    try {
      return worker.run(options);
    } catch (...) {
      log.set_forward({});  // the channel may be the problem
      throw;
    }
  }
  // The direct mode (13.6; ADR-009, point 6).
  StandardResultWriterFactory writers(out);
  DirectSink sink(writers, options, files, cases_dir, log, clock, std::string(program));
  Worker worker(registry(), graphs, references, files, result_files, clock, log, sink, build,
                cases_dir);
  int code = 0;
  try {
    code = worker.run(options);
  } catch (const UsageError&) {
    throw;  // run_main: exit code 2
  } catch (const EnvironmentError& error) {
    log.fail(error.what());
    return 3;
  } catch (const Error& error) {  // InputError, IoError: for example the file of --csv (13.8)
    log.fail(error.what());
    return 1;
  }
  const int summary_code = sink.finish(std::cerr);
  return code != 0 ? code : summary_code;
}

}  // namespace

int run_main(int argc, char** argv, const std::filesystem::path& cases_dir) {
  // The kept stdout carries the results only (13.8): help, version, list
  // and the CSV rows. Descriptor 1 then points to stderr, so a print of
  // student code cannot reach the CSV output.
  const int kept = keep_stdout();
  FdOutputBuffer out_buffer(kept);
  std::ostream out(&out_buffer);
  if (kept < 0) {
    out.setstate(std::ios::badbit);
  }
  Log log(std::cerr);
  const std::string program = argc > 0 && argv[0] != nullptr ? argv[0] : "runner";
  try {
    // 13.3: the problems of the registration stop the program before it
    // reads the options.
    const Registry& the_registry = registry();
    if (!the_registry.problems().empty()) {
      for (const std::string& problem : the_registry.problems()) {
        log.fail(problem);
      }
      return 1;
    }
    std::vector<std::string_view> args;
    for (int i = 1; i < argc; ++i) {
      args.emplace_back(argv[i]);  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    }
    runner::CommandLine command;
    try {
      command = runner::parse_command_line(args);
    } catch (const UsageError& error) {
      log.fail(error.what());
      log.info("run '" + display_name(std::filesystem::path(program)) + " --help' for the options");
      return 2;
    }
    switch (command.action) {
      case runner::Action::help:
        out << runner::help_text() << program_text(the_registry) << std::flush;
        return out ? 0 : 1;
      case runner::Action::version: {
        std::vector<std::string_view> backends;
        for (const Backend backend : compiled_backends()) {
          backends.push_back(backend_name(backend));
        }
        out << version_text(build_info(), backends) << std::flush;
        return out ? 0 : 1;
      }
      case runner::Action::list:
        out << list_text(the_registry) << std::flush;
        return out ? 0 : 1;
      case runner::Action::run:
        break;
    }
    if (command.options.worker) {
      try {
        return run_worker(command.options, cases_dir, out, log, program);
      } catch (const UsageError& error) {
        log.fail(error.what());
        return 2;
      } catch (const ChannelWriteError&) {
        return 1;  // no channel is left for a message (13.6)
      }
    }
    const FileSystemOpener files{};
    const SteadyClock clock{};
    PosixLauncher launcher(self_program(program));
    StandardResultWriterFactory writers(out);
    Supervisor supervisor(the_registry, launcher, writers, files, clock, log, build_info(),
                          cases_dir, std::cerr);
    return supervisor.run(command.options, program);
  } catch (const std::exception& error) {
    // 13.9: the worker ends without `end`; the supervisor then writes crash
    // rows (rules/layer-0/resilience.md, rule 1.2).
    log.fail(std::string("internal error: ") + error.what());
    return 1;
  }
}

}  // namespace sagmal
