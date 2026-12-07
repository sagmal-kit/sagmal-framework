// sagmal_convert: a Matrix Market file to a .csrbin file of the graph suite
// (docs/decisions.md, ADR-005, point 2, and ADR-012, point 2; docs/plan.md,
// step 8, DC8-5). It keeps the largest connected component of the
// undirected graph and gives its vertices new numbers in the same order.

#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "largest_component.hpp"
#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/csrbin.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/core/internal/text.hpp"

namespace {

namespace fs = std::filesystem;

constexpr int exit_ok = 0;
constexpr int exit_fail = 1;
constexpr int exit_usage = 2;

constexpr std::string_view help_text =
    "Usage:\n"
    "  sagmal_convert [--values] <input.mtx> <output.csrbin>\n"
    "  sagmal_convert --help\n"
    "  sagmal_convert --version\n"
    "\n"
    "Reads a Matrix Market file, makes the graph undirected, keeps its largest\n"
    "connected component and writes it as a .csrbin file. The vertices of the\n"
    "component keep their order. If two components have the same size, the\n"
    "component with the smallest vertex stays.\n"
    "--values  keep the values; each must be an integer from 1 to 1024.\n"
    "          Without it, the file has the pattern only (the graph suite).\n"
    "Exit codes: 0 success, 1 failure, 2 wrong use.\n";

struct Arguments {
  bool values = false;
  fs::path input;
  fs::path output;
};

Arguments parse(std::span<char*> args) {
  Arguments arguments;
  std::vector<std::string_view> files;
  for (const char* arg : args) {
    const std::string_view text(arg);
    if (text == "--values") {
      arguments.values = true;
    } else if (text.starts_with("--")) {
      throw sagmal::UsageError("unknown option " + sagmal::text::quoted(text));
    } else {
      files.push_back(text);
    }
  }
  if (files.size() != 2) {
    throw sagmal::UsageError("give one input file and one output file");
  }
  arguments.input = fs::path(files[0]);
  arguments.output = fs::path(files[1]);
  if (arguments.output.extension() != ".csrbin") {
    throw sagmal::UsageError("the output file must have the extension .csrbin");
  }
  return arguments;
}

void convert(const Arguments& arguments, sagmal::Log& log) {
  using sagmal::text::format_int;
  const std::string name = sagmal::display_name(arguments.input);
  const sagmal::FileSystemOpener opener;
  const std::unique_ptr<std::istream> in = opener.open(arguments.input);
  const sagmal::ValueCheck check =
      arguments.values ? sagmal::ValueCheck::weight : sagmal::ValueCheck::finite;

  sagmal::NormalizeResult result = sagmal::normalize(sagmal::read_matrix_market(*in, name, check));
  sagmal::NormalForm form = std::move(result.form);
  sagmal::Corrections corrections = result.corrections;
  const bool had_values = !form.values.empty();
  if (!arguments.values) {
    form.values.clear();
  }
  if (!sagmal::is_symmetric(form.structure, form.values)) {
    sagmal::NormalizeResult undirected = sagmal::make_undirected(form);
    form = std::move(undirected.form);
    corrections.added += undirected.corrections.added;
    corrections.unequal += undirected.corrections.unequal;
  }
  sagmal::warn_corrections(log, name, corrections, arguments.values && had_values, false);

  const sagmal::index_t vertices = form.structure.rows();
  sagmal::tools::ComponentResult component = sagmal::tools::keep_largest_component(form);
  if (component.components > 1) {
    log.info("graph '" + name + "': " + format_int(component.components) +
             " connected components; the largest has " +
             format_int(component.form.structure.rows()) + " of " + format_int(vertices) +
             " vertices; " + format_int(component.removed_entries) + " entries removed");
  }

  sagmal::FileSystemResultFiles files;
  const std::string target = sagmal::display_name(arguments.output);
  sagmal::write_through_part(files, arguments.output, [&](std::ostream& out) {
    sagmal::write_csrbin(out, component.form, target);
  });
  log.ok("wrote " + target + ": " + format_int(component.form.structure.rows()) + " vertices, " +
         format_int(component.form.structure.entries()) + " entries, graph hash " +
         sagmal::text::format_hex16(
             sagmal::graph_hash(component.form.structure, component.form.values)));
}

}  // namespace

int main(int argc, char** argv) {
  sagmal::Log log(std::cerr);
  const std::span<char*> args(argv + 1, static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
  if (args.size() == 1 && std::string_view(args[0]) == "--help") {
    std::cout << help_text << std::flush;
    return std::cout ? exit_ok : exit_fail;
  }
  if (args.size() == 1 && std::string_view(args[0]) == "--version") {
    std::cout << sagmal::version_text(sagmal::build_info(), {}) << std::flush;
    return std::cout ? exit_ok : exit_fail;
  }
  Arguments arguments;
  try {
    arguments = parse(args);
  } catch (const sagmal::UsageError& e) {
    log.fail(e.what());
    std::cerr << help_text;
    return exit_usage;
  }
  try {
    convert(arguments, log);
  } catch (const sagmal::Error& e) {
    log.fail(e.what());
  } catch (const std::exception& e) {
    log.fail(std::string("internal error: ") + e.what());
  }
  log.print_summary(std::cerr);
  return log.exit_code();
}
