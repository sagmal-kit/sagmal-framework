#include "sagmal/core/internal/graph_source.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"

namespace sagmal {

namespace {

constexpr std::array<std::pair<std::string_view, GraphFormat>, 2> graph_formats{{
    {".mtx", GraphFormat::matrix_market},
    {".csrbin", GraphFormat::csrbin},
}};

constexpr std::array<std::string_view, 4> compressed_extensions{".gz", ".bz2", ".xz", ".zip"};

}  // namespace

std::string_view source_kind_name(SourceKind kind) noexcept {
  return kind == SourceKind::file ? "file" : "generator";
}

GraphFormat graph_format_of(const std::filesystem::path& file) {
  const std::string extension = file.extension().string();
  const auto* const format =
      std::find_if(graph_formats.begin(), graph_formats.end(),
                   [&](const auto& entry) { return entry.first == extension; });
  if (format != graph_formats.end()) {
    return format->second;
  }
  if (std::find(compressed_extensions.begin(), compressed_extensions.end(), extension) !=
      compressed_extensions.end()) {
    throw InputError(display_name(file),
                     "compressed files are not supported; unpack the file first");
  }
  throw InputError(display_name(file),
                   "unknown graph file type '" + extension + "'; use .mtx or .csrbin");
}

std::string_view suite_group_name(SuiteGroup group) noexcept {
  return group == SuiteGroup::large ? "large" : "medium";
}

std::optional<SuiteGroup> suite_group(const GraphSource& source) {
  if (source.kind != SourceKind::file) {
    return std::nullopt;
  }
  std::error_code error;
  const std::filesystem::path absolute = std::filesystem::absolute(source.file, error);
  if (error) {
    return std::nullopt;
  }
  // lexically_normal follows no symbolic link: the name in the given path
  // counts (15.3.5).
  const std::filesystem::path folder = absolute.lexically_normal().parent_path().filename();
  for (const SuiteGroup group : {SuiteGroup::medium, SuiteGroup::large}) {
    if (folder == std::filesystem::path(suite_group_name(group))) {
      return group;
    }
  }
  return std::nullopt;
}

}  // namespace sagmal
