// The source of a graph: a file or a generator (docs/decisions.md, ADR-005).

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <utility>

#include "sagmal/core/internal/generators.hpp"

namespace sagmal {

enum class SourceKind : std::uint8_t { file, generator };

// "file" or "generator".
[[nodiscard]] std::string_view source_kind_name(SourceKind kind) noexcept;

enum class GraphFormat : std::uint8_t { matrix_market, csrbin };

// ".mtx" or ".csrbin" (case-sensitive). Throws
// InputError(display_name(file), reason):
// ".gz", ".bz2", ".xz", ".zip": "compressed files are not supported; unpack the file first";
// other: "unknown graph file type '<ext>'; use .mtx or .csrbin".
[[nodiscard]] GraphFormat graph_format_of(const std::filesystem::path& file);

// A graph file (SourceKind::file) or a generator spec. Only the member of
// the kind has a value; the other keeps its default.
// A plain struct, not a std::variant: nvcc 12.2 (the minimum CUDA version,
// ADR-007, point 2) with libstdc++ 12 in C++20 mode cannot destroy a
// std::variant with a non-trivial alternative.
struct GraphSource {
  SourceKind kind = SourceKind::file;
  std::filesystem::path file;
  GeneratorSpec generator;

  GraphSource() = default;
  // Implicit, as the alternatives of a variant.
  GraphSource(std::filesystem::path path) : file(std::move(path)) {}
  GraphSource(GeneratorSpec spec) : kind(SourceKind::generator), generator(std::move(spec)) {}

  friend bool operator==(const GraphSource& lhs, const GraphSource& rhs) = default;
};

// The group of a graph of the suite (ADR-012, points 3 and 4; architecture
// 14.4, 15.3.5).
enum class SuiteGroup : std::uint8_t { medium, large };

// "medium" or "large": the names of the folders of the suite.
[[nodiscard]] std::string_view suite_group_name(SuiteGroup group) noexcept;

// The group of a graph file: the last folder of the normal absolute path has
// exactly the name "medium" or "large" (architecture 15.3.5; DC9.1-15). A
// relative path uses the current folder of the process. No value for a
// generator, for a file in another folder, and for an error of the file
// system. It reads no file and throws no filesystem_error.
[[nodiscard]] std::optional<SuiteGroup> suite_group(const GraphSource& source);

}  // namespace sagmal
