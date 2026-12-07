// The parser of the runner options, the help text and the inverse of the
// parser (docs/plan.md, step 6, D17 and D18; docs/architecture.md, 13.22).
// One table drives the three functions.

#include "runner/options_parser.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/names.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal::runner {

namespace {

enum class Id : std::uint8_t {
  part,
  variant,
  mode,
  backend,
  threads,
  graph,
  generator,
  reference,
  case_key,
  param,
  repetitions,
  seed,
  timeout,
  csv,
  result_dir,
  worker,
  channel,
  help,
  version,
  list
};

struct OptionRow {
  Id id;
  std::string_view name;         // without "--"
  std::string_view placeholder;  // empty for a flag
  bool repeatable;
  bool flag;
  bool debugging;  // the help shows the option under "Debugging"
  std::string_view description;
};

constexpr std::array<OptionRow, 20> option_table{{
    {Id::part, "part", "<name>", false, false, false, "The part to run, for example spmv."},
    {Id::variant, "variant", "<name[,name...]>", false, false, false,
     "The variants to run, separated by commas."},
    {Id::mode, "mode", "<seq|kokkos|all>", false, false, false, "The forms to run."},
    {Id::backend, "backend", "<auto|Serial|OpenMP|Cuda>", false, false, false,
     "The Kokkos backend (case-sensitive)."},
    {Id::threads, "threads", "<1..4096>", false, false, false, "The number of CPU threads."},
    {Id::graph, "graph", "<file>", false, false, false,
     "The graph file (.mtx or .csrbin). Without --graph and --generator, a kernel runs its "
     "small cases."},
    {Id::generator, "generator", "<name[:key=int,...]>", false, false, false,
     "A generated graph. Give at most one of --graph and --generator."},
    {Id::reference, "reference", "<file>", false, false, false, "The reference data file."},
    {Id::case_key, "case", "<key>", false, false, false, "Run only this case."},
    {Id::param, "param", "<name=value>", true, false, false,
     "A parameter of the part. The option can be given more than one time."},
    {Id::repetitions, "repetitions", "<1..1000>", false, false, false,
     "The number of timed repetitions."},
    {Id::seed, "seed", "<uint64>", false, false, false, "The one seed of the run."},
    {Id::timeout, "timeout", "<seconds>", false, false, false,
     "The time limit of each worker, at most 86400 seconds."},
    {Id::csv, "csv", "<file>", false, false, false, "Append the result rows to this CSV file."},
    {Id::result_dir, "result-dir", "<folder>", false, false, false,
     "Write the full result of each variant, form and case into this folder. The folder must "
     "exist."},
    {Id::worker, "worker", "", false, true, true,
     "Internal role of the worker process. Needs one variant and --mode seq or kokkos."},
    {Id::channel, "channel", "<3..1023>", false, false, true,
     "Internal: the descriptor of the channel to the supervisor. Needs --worker."},
    {Id::help, "help", "", false, true, false, "Show this help and stop."},
    {Id::version, "version", "", false, true, false, "Show the version and stop."},
    {Id::list, "list", "", false, true, false, "Show the registered variants and stop."},
}};

const OptionRow* find_option(std::string_view name) noexcept {
  for (const OptionRow& row : option_table) {
    if (row.name == name) {
      return &row;
    }
  }
  return nullptr;
}

// An argument that holds a folder is shown without the folder, because logs
// contain no absolute paths (rules/layer-2/sagmal-framework.md, part 5).
std::string argument_in_quotes(std::string_view argument) {
  if (argument.find('/') == std::string_view::npos) {
    return text::quoted(argument);
  }
  return text::quoted(display_name(std::filesystem::path(std::string(argument))));
}

std::string option_text(const OptionRow& row) { return "--" + std::string(row.name); }

[[noreturn]] void refuse_value(const OptionRow& row, std::string_view value,
                               std::string_view rule) {
  throw UsageError(option_text(row) + ": " + text::quoted(value) + " is not valid; " +
                   std::string(rule));
}

std::int64_t integer_in(const OptionRow& row, std::string_view value, std::int64_t low,
                        std::int64_t high) {
  const auto parsed = text::parse_int64(value);
  if (!parsed.ok() || parsed.value < low || parsed.value > high) {
    refuse_value(row, value,
                 "use an integer in " + text::format_int(low) + ".." + text::format_int(high));
  }
  return parsed.value;
}

std::vector<std::string> parse_variants(const OptionRow& row, std::string_view value) {
  std::vector<std::string> variants;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = value.find(',', start);
    const std::string_view name = value.substr(
        start, comma == std::string_view::npos ? std::string_view::npos : comma - start);
    if (name.empty()) {
      throw UsageError(option_text(row) + ": the list " + text::quoted(value) +
                       " has an empty name");
    }
    if (!names::is_variant(name)) {
      refuse_value(row, name, "a variant name is [a-z0-9][a-z0-9_-]{0,63}");
    }
    for (const std::string& known : variants) {
      if (known == name) {
        throw UsageError(option_text(row) + ": the variant " + text::quoted(name) +
                         " is given two times");
      }
    }
    variants.emplace_back(name);
    if (comma == std::string_view::npos) {
      return variants;
    }
    start = comma + 1;
  }
}

void add_param(const OptionRow& row, std::string_view value, RunOptions& options) {
  const std::size_t equal = value.find('=');
  if (equal == std::string_view::npos) {
    refuse_value(row, value, "use name=value");
  }
  const std::string_view name = value.substr(0, equal);
  const std::string_view param_value = value.substr(equal + 1);
  if (!names::is_measure(name)) {
    refuse_value(row, value, "a parameter name is [a-z][a-z0-9_]{0,31}");
  }
  if (param_value.empty()) {
    throw UsageError(option_text(row) + ": the parameter " + text::quoted(name) +
                     " has an empty value");
  }
  for (const char c : param_value) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == ' ' || byte < 0x20U || byte == 0x7FU) {
      throw UsageError(option_text(row) + ": the value of the parameter " + text::quoted(name) +
                       " contains a blank or a control byte");
    }
  }
  for (const auto& known : options.params) {
    if (known.first == name) {
      throw UsageError(option_text(row) + ": the parameter " + text::quoted(name) +
                       " is given two times");
    }
  }
  options.params.emplace_back(std::string(name), std::string(param_value));
}

void apply(const OptionRow& row, std::string_view value, RunOptions& options) {
  switch (row.id) {
    case Id::part:
      if (!names::is_part(value)) {
        refuse_value(row, value, "a part name is [a-z0-9][a-z0-9-]{0,31}");
      }
      options.part = std::string(value);
      break;
    case Id::variant:
      options.variants = parse_variants(row, value);
      break;
    case Id::mode: {
      const auto mode = mode_from_name(value);
      if (!mode.has_value()) {
        refuse_value(row, value, "use seq, kokkos or all");
      }
      options.mode = *mode;
      break;
    }
    case Id::backend: {
      const auto backend = backend_from_name(value);
      if (!backend.has_value()) {
        refuse_value(row, value, "use auto, Serial, OpenMP or Cuda (case-sensitive)");
      }
      options.backend = *backend;
      break;
    }
    case Id::threads:
      options.threads = static_cast<int>(integer_in(row, value, 1, limits::max_threads));
      break;
    case Id::graph: {
      const std::filesystem::path file{std::string(value)};
      try {
        static_cast<void>(graph_format_of(file));
      } catch (const InputError& error) {
        throw UsageError(option_text(row) + ": " + error.what());
      }
      options.graph = file;
      break;
    }
    case Id::generator:
      options.graph = parse_generator_spec(value);
      break;
    case Id::reference:
      options.reference = std::filesystem::path{std::string(value)};
      break;
    case Id::case_key:
      if (!names::is_key(value)) {
        refuse_value(row, value, "a case key is [A-Za-z0-9_.:=/+-]{1,128}");
      }
      options.case_key = std::string(value);
      break;
    case Id::param:
      add_param(row, value, options);
      break;
    case Id::repetitions:
      options.repetitions = static_cast<int>(integer_in(row, value, 1, limits::max_repetitions));
      break;
    case Id::seed: {
      const auto parsed = text::parse_uint64(value);
      if (!parsed.ok()) {
        refuse_value(row, value, "use an unsigned 64-bit decimal integer");
      }
      options.seed = parsed.value;
      break;
    }
    case Id::timeout: {
      const auto parsed = text::parse_real(value);
      if (!parsed.ok() || !std::isfinite(parsed.value) || parsed.value <= 0.0 ||
          parsed.value > limits::max_timeout_s) {
        refuse_value(row, value, "use seconds greater than 0 and at most 86400");
      }
      options.timeout_s = parsed.value;
      break;
    }
    case Id::csv:
      options.csv = std::filesystem::path{std::string(value)};
      break;
    case Id::result_dir:
      options.result_dir = std::filesystem::path{std::string(value)};
      break;
    case Id::worker:
      options.worker = true;
      break;
    case Id::channel:
      options.channel =
          static_cast<int>(integer_in(row, value, limits::min_channel_fd, limits::max_channel_fd));
      break;
    case Id::help:
    case Id::version:
    case Id::list:
      break;
  }
}

// The combinations of options (docs/architecture.md, 13.22). The rules that
// need the part (a graph for a part without small cases, --param, --case
// for cc) are checks of the supervisor.
void check_combination(const RunOptions& options,
                       const std::array<bool, option_table.size()>& seen) {
  const auto given = [&seen](Id id) { return seen.at(static_cast<std::size_t>(id)); };
  if (options.part.empty()) {
    throw UsageError("the option --part is required");
  }
  if (given(Id::graph) && given(Id::generator)) {
    throw UsageError("give at most one of --graph and --generator");
  }
  if (!options.graph.has_value()) {
    for (const Id id : {Id::reference, Id::seed}) {
      if (given(id)) {
        throw UsageError("--" + std::string(option_table.at(static_cast<std::size_t>(id)).name) +
                         " needs --graph or --generator; the small cases have fixed inputs");
      }
    }
  }
  if (options.worker && (options.variants.size() != 1 || options.mode == Mode::all)) {
    throw UsageError("--worker needs exactly one --variant and --mode seq or kokkos");
  }
  if (options.channel.has_value() && !options.worker) {
    throw UsageError("--channel is an internal option of --worker");
  }
}

}  // namespace

namespace {

// The value of an option at args[i]. The two-word form moves i to the value.
std::string_view take_value(std::span<const std::string_view> args, std::size_t& i,
                            const OptionRow& row, std::size_t equal) {
  const std::string_view arg = args[i];
  if (row.flag) {
    if (equal != std::string_view::npos) {
      throw UsageError("the option " + option_text(row) + " takes no value");
    }
    return {};
  }
  std::string_view value;
  if (equal != std::string_view::npos) {
    value = arg.substr(equal + 1);
  } else {
    if (i + 1 >= args.size() || args[i + 1].substr(0, 2) == "--") {
      throw UsageError("the option " + option_text(row) +
                       " needs a value; use --name=value for a value that starts with '--'");
    }
    value = args[++i];
  }
  if (value.empty()) {
    throw UsageError("the option " + option_text(row) + " has an empty value");
  }
  return value;
}

std::optional<std::string> join_variants(const std::vector<std::string>& variants) {
  if (variants.empty()) {
    return std::nullopt;
  }
  std::string list;
  for (const std::string& variant : variants) {
    if (!list.empty()) {
      list.push_back(',');
    }
    list += variant;
  }
  return list;
}

std::optional<std::string> path_text(const std::optional<std::filesystem::path>& path) {
  if (!path.has_value()) {
    return std::nullopt;
  }
  return path->string();
}

std::optional<std::string> graph_text(const std::optional<GraphSource>& source, bool generator) {
  if (!source.has_value()) {
    return std::nullopt;
  }
  if (source->kind == SourceKind::file) {
    if (generator) {
      return std::nullopt;
    }
    return source->file.string();
  }
  if (!generator) {
    return std::nullopt;
  }
  return format_generator_spec(source->generator);
}

std::optional<std::string> text_unless(bool is_default, std::string text) {
  if (is_default) {
    return std::nullopt;
  }
  return text;
}

// The value that to_arguments writes for one option. No value: the option
// keeps its default. --param and the flags are not handled here.
std::optional<std::string> argument_value(Id id, const RunOptions& options) {
  switch (id) {
    case Id::part:
      return options.part;
    case Id::variant:
      return join_variants(options.variants);
    case Id::mode:
      return text_unless(options.mode == defaults::mode, std::string(mode_name(options.mode)));
    case Id::backend:
      return text_unless(options.backend == defaults::backend,
                         std::string(backend_name(options.backend)));
    case Id::threads:
      return text_unless(!options.threads.has_value(),
                         text::format_int(options.threads.value_or(0)));
    case Id::graph:
      return graph_text(options.graph, false);
    case Id::generator:
      return graph_text(options.graph, true);
    case Id::reference:
      return path_text(options.reference);
    case Id::case_key:
      return options.case_key;
    case Id::repetitions:
      return text_unless(options.repetitions == defaults::repetitions,
                         text::format_int(options.repetitions));
    case Id::seed:
      return text_unless(options.seed == defaults::seed, text::format_uint(options.seed));
    case Id::timeout:
      return text_unless(options.timeout_s == defaults::timeout_s,
                         text::format_real(options.timeout_s));
    case Id::csv:
      return path_text(options.csv);
    case Id::result_dir:
      return path_text(options.result_dir);
    case Id::channel:
      return text_unless(!options.channel.has_value(),
                         text::format_int(options.channel.value_or(0)));
    case Id::param:
    case Id::worker:
    case Id::help:
    case Id::version:
    case Id::list:
      break;
  }
  return std::nullopt;
}

}  // namespace

CommandLine parse_command_line(std::span<const std::string_view> args) {
  CommandLine result;
  for (const std::string_view arg : args) {
    if (arg == "--help") {
      result.action = Action::help;
      return result;
    }
    if (arg == "--version") {
      result.action = Action::version;
      return result;
    }
    if (arg == "--list") {
      result.action = Action::list;
      return result;
    }
  }
  std::array<bool, option_table.size()> seen{};
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg.size() < 3 || arg.substr(0, 2) != "--") {
      throw UsageError("unexpected argument " + argument_in_quotes(arg) +
                       "; options start with '--'");
    }
    const std::size_t equal = arg.find('=');
    const std::string_view name =
        arg.substr(2, equal == std::string_view::npos ? std::string_view::npos : equal - 2);
    const OptionRow* row = find_option(name);
    if (row == nullptr) {
      throw UsageError("unknown option " + argument_in_quotes("--" + std::string(name)));
    }
    const auto index = static_cast<std::size_t>(row - option_table.data());
    if (seen.at(index) && !row->repeatable) {
      throw UsageError("the option " + option_text(*row) + " is given two times");
    }
    seen.at(index) = true;
    apply(*row, take_value(args, i, *row, equal), result.options);
  }
  check_combination(result.options, seen);
  return result;
}

std::vector<std::string> to_arguments(const RunOptions& options) {
  std::vector<std::string> args;
  for (const OptionRow& row : option_table) {
    const std::string head = option_text(row) + "=";
    if (row.id == Id::param) {
      for (const auto& [name, value] : options.params) {
        std::string arg = head;
        arg += name;
        arg.push_back('=');
        arg += value;
        args.push_back(std::move(arg));
      }
    } else if (row.id == Id::worker) {
      if (options.worker) {
        args.push_back(option_text(row));
      }
    } else if (const auto value = argument_value(row.id, options)) {
      args.push_back(head + *value);
    }
  }
  return args;
}

namespace {

std::string default_text(Id id) {
  switch (id) {
    case Id::part:
      return "required";
    case Id::variant:
      return "all variants";
    case Id::mode:
      return std::string(mode_name(defaults::mode));
    case Id::backend:
      return std::string(backend_name(defaults::backend));
    case Id::threads:
      return "Kokkos decides";
    case Id::reference:
      return "the .ref file next to the graph file";
    case Id::case_key:
      return "all cases";
    case Id::param:
      return "the defaults of the part";
    case Id::repetitions:
      return text::format_int(defaults::repetitions);
    case Id::seed:
      return text::format_uint(defaults::seed);
    case Id::timeout:
      return text::format_real(defaults::timeout_s);
    case Id::csv:
      return "standard output";
    case Id::result_dir:
      return "no result files";
    case Id::graph:
    case Id::generator:
    case Id::worker:
    case Id::channel:
    case Id::help:
    case Id::version:
    case Id::list:
      break;
  }
  return {};
}

void append_option(std::string& out, const OptionRow& row) {
  std::string head = "  " + option_text(row);
  if (!row.flag) {
    head += " " + std::string(row.placeholder);
  }
  out += head + "\n      " + std::string(row.description);
  const std::string fallback = default_text(row.id);
  if (!fallback.empty()) {
    out += " Default: " + fallback + ".";
  }
  out += "\n";
}

}  // namespace

std::string help_text() {
  std::string out =
      "Usage: <runner> --part <name> [--graph <file> | --generator <spec>] [options]\n"
      "Each option with a value takes the form --name value or --name=value.\n\nOptions:\n";
  for (const OptionRow& row : option_table) {
    if (!row.debugging) {
      append_option(out, row);
    }
  }
  out += "\nDebugging:\n";
  for (const OptionRow& row : option_table) {
    if (row.debugging) {
      append_option(out, row);
    }
  }
  out += "\nGenerators (--generator name[:key=int,...]):\n";
  for (const GeneratorInfo& info : generator_list()) {
    out += "  " + std::string(info.name) + ": " + std::string(info.description) + "\n";
    for (const GeneratorParameter& parameter : info.parameters) {
      out += "      " + std::string(parameter.name) + " in " + text::format_int(parameter.min) +
             ".." + text::format_int(parameter.max);
      if (parameter.default_value.has_value()) {
        out += ", default " + text::format_int(*parameter.default_value);
      } else {
        out += ", required";
      }
      out += ": " + std::string(parameter.description) + "\n";
    }
  }
  return out;
}

}  // namespace sagmal::runner
