// The full-result file of one run (docs/architecture.md, 13.23).

#include "sagmal/registry/internal/result_file.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <ostream>
#include <string>
#include <string_view>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal {

namespace {

constexpr std::uint64_t bytes_per_mb = 1000000;

// "about 140 MB": the size in MB, rounded to the nearest MB, at least 1.
std::string about_mb(std::uint64_t bytes) {
  const std::uint64_t mb = (bytes + (bytes_per_mb / 2)) / bytes_per_mb;
  return "about " + text::format_uint(mb == 0 ? 1 : mb) + " MB";
}

// The space check and the .part sequence of both overloads (13.23).
// `bytes` is the size that the check compares with the free space.
bool write_checked(ResultFiles& files, RunSink& sink, const std::filesystem::path& folder,
                   const std::string& name, std::uint64_t bytes,
                   const std::function<void(std::ostream&)>& body) {
  try {
    if (bytes > files.free_bytes(folder)) {
      sink.error("not enough space for the result file " + name + " (" + about_mb(bytes) + ")");
      return false;
    }
    write_through_part(files, folder / name, body);
    return true;
  } catch (const IoError& error) {  // write_through_part discarded the .part file
    sink.error("cannot write the result file " + name + ": " + error.reason());
    return false;
  }
}

}  // namespace

std::string result_form_name(Mode mode, Backend backend) {
  if (mode == Mode::seq) {
    return std::string(mode_name(mode));
  }
  return std::string(mode_name(mode)) + "-" + std::string(backend_name(backend));
}

std::string result_input_name(const GraphIdentity& graph) {
  if (graph.source == SourceKind::generator) {
    return graph.name;
  }
  return std::filesystem::path(graph.name).stem().string();
}

std::string result_file_name(std::string_view part, std::string_view variant, std::string_view form,
                             std::string_view input, std::string_view case_key) {
  std::string key(case_key);
  for (char& c : key) {
    if (c == '/') {
      c = '.';
    }
  }
  std::string name;
  name.append(part).append(".").append(variant).append(".").append(form).append(".");
  name.append(input).append(".").append(key).append(".txt");
  return name;
}

std::string result_file_name(const WorkerContext& context, std::string_view input,
                             std::string_view case_key) {
  return result_file_name(context.row.part, context.row.variant,
                          result_form_name(context.row.mode, context.row.backend), input, case_key);
}

bool ResultFileChoice::wanted(int repetition, bool failed) const noexcept {
  return !failed_written_ && (repetition == 0 || failed);
}

void ResultFileChoice::written(bool failed) noexcept {
  failed_written_ = failed_written_ || failed;
}

bool write_result_file(ResultFiles& files, RunSink& sink, const std::filesystem::path& folder,
                       const std::string& name, const VectorView& values) {
  const int words = vector_kind_words(values.kind);
  const auto length = static_cast<index_t>(values.words.size() / static_cast<std::size_t>(words));
  return write_checked(files, sink, folder, name, vector_file_size_limit(values.kind, length),
                       [&](std::ostream& out) { write_vector_file(out, values, name); });
}

bool write_result_file(ResultFiles& files, RunSink& sink, const std::filesystem::path& folder,
                       const std::string& name, const MatrixView& matrix) {
  // The exact size: the upper limit of the vector file would refuse large K2
  // files that fit (15.6.5).
  return write_checked(files, sink, folder, name, matrix_file_size(matrix),
                       [&](std::ostream& out) { write_matrix_file(out, matrix, name); });
}

}  // namespace sagmal
