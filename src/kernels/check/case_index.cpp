// The index of the small kernel cases, as far as K1 and K2 share it
// (docs/architecture.md, 13.21, DI 22 and 15.6.3).

#include "sagmal/kernels/internal/case_index.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/names.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal::kernels {

namespace {

constexpr std::string_view index_magic = "sagmal-cases";
constexpr std::string_view index_version = "1";

// The stream of <folder>/cases.txt. The check for a missing file comes
// before the open, so the message names no path (13.22).
std::unique_ptr<std::istream> open_index(const InputOpener& files,
                                         const std::filesystem::path& folder) {
  const std::filesystem::path file = folder / std::string(case_index_name);
  if (!files.exists(file)) {
    throw InputError(case_index_name, missing_cases_message);
  }
  return files.open(file);
}

}  // namespace

bool valid_case_path(std::string_view path) noexcept {
  if (path.empty() || path.front() == '/' || path.back() == '/' ||
      path.find('\\') != std::string_view::npos) {
    return false;
  }
  std::size_t start = 0;
  while (start <= path.size()) {
    const std::size_t end = std::min(path.find('/', start), path.size());
    const std::string_view part = path.substr(start, end - start);
    if (part.empty() || part == "." || part == "..") {
      return false;
    }
    start = end + 1;
  }
  return true;
}

std::string case_source(std::string_view key, const std::filesystem::path& file) {
  return std::string(key) + ": " + display_name(file);
}

CaseIndexReader::CaseIndexReader(const InputOpener& files, const std::filesystem::path& folder,
                                 std::string_view part)
    : in_(open_index(files, folder)), lines_(*in_, std::string(case_index_name)) {
  if (!lines_.next()) {
    throw InputError(case_index_name, PositionKind::line, 1, "the file is empty");
  }
  if (fields().size() != 2 || fields()[0] != index_magic || fields()[1] != index_version) {
    fail("expected 'sagmal-cases 1'");
  }
  // Line 2 and line 3: exactly the first field and one value.
  const auto header = [&](std::uint64_t number, std::string_view first) {
    if (!lines_.next()) {
      throw InputError(case_index_name, PositionKind::line, number,
                       "the line '" + std::string(first) + " ...' is missing");
    }
    if (fields().size() != 2 || fields()[0] != first) {
      fail("expected '" + std::string(first) + " <value>'");
    }
    return fields()[1];
  };
  if (header(2, "part") != part) {
    fail("expected 'part " + std::string(part) + "'");
  }
  const auto seed = text::parse_uint64(header(3, "seed"));
  if (!seed.ok()) {
    fail("the seed is not an integer from 0 to 2^64 - 1");
  }
  seed_ = seed.value;
}

bool CaseIndexReader::next_case() {
  while (lines_.next()) {
    if (!fields().empty() && fields().front().front() != '#') {
      return true;
    }
  }
  return false;
}

std::filesystem::path CaseIndexReader::case_path(std::string_view field,
                                                 std::string_view what) const {
  if (!valid_case_path(field)) {
    fail("the " + std::string(what) + " file '" + text::ascii_only(field) +
         "' is not a relative path with '/' and without '..'");
  }
  return {std::string(field)};
}

void CaseIndexReader::check_key(std::string_view key, std::string_view semiring,
                                std::string_view mask) const {
  const std::size_t slash = key.find('/');
  const std::string suffix = "/" + std::string(semiring) + "/" + std::string(mask);
  if (!names::is_key(key) || slash == 0 || slash == std::string_view::npos ||
      key.size() <= suffix.size() ||
      key.compare(key.size() - suffix.size(), suffix.size(), suffix) != 0 ||
      slash != key.size() - suffix.size()) {
    fail("the key '" + text::ascii_only(key) + "' is not '<input>/" + std::string(semiring) + "/" +
         std::string(mask) + "'");
  }
}

void CaseIndexReader::add_key(const std::string& key) {
  if (!keys_.insert(key).second) {
    fail("the key '" + key + "' occurs two times");
  }
}

}  // namespace sagmal::kernels
