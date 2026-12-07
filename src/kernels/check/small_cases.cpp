// The reader of the small public K1 cases (docs/architecture.md, 13.20 and
// 13.21).

#include "sagmal/kernels/internal/small_cases.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/vector_file.hpp"

namespace sagmal::spmv {

namespace {

constexpr std::string_view index_name = kernels::case_index_name;
constexpr std::string_view no_mask_file = kernels::no_field;
constexpr std::size_t case_fields = 7;

using IndexLines = kernels::CaseIndexReader;

SmallCaseLine parse_case_line(const IndexLines& lines) {
  const auto& f = lines.fields();
  if (f.size() != case_fields) {
    lines.fail(
        "expected 7 fields '<key> <p_semiring> <p_mask> <matrix> <x> <mask or -> "
        "<expected>', found " +
        std::to_string(f.size()));
  }
  SmallCaseLine line;
  line.key = std::string(f[0]);
  line.semiring = std::string(f[1]);
  line.mask = std::string(f[2]);
  if (find_test_semiring(line.semiring) == nullptr) {
    lines.fail("unknown semiring " + text::quoted(line.semiring));
  }
  if (!is_mask_key(line.mask)) {
    lines.fail("unknown mask " + text::quoted(line.mask));
  }
  lines.check_key(line.key, line.semiring, line.mask);
  line.matrix = lines.case_path(f[3], "matrix");
  line.x = lines.case_path(f[4], "x");
  if (f[5] == no_mask_file) {
    if (line.mask != "none") {
      lines.fail("the mask '" + line.mask + "' needs a mask file, not '-'");
    }
  } else {
    if (line.mask == "none") {
      lines.fail("the mask 'none' has no mask file; write '-'");
    }
    line.mask_file = lines.case_path(f[5], "mask");
  }
  line.expected = lines.case_path(f[6], "expected");
  return line;
}

// The source of a message about a file of a case: the key and the file name
// without its folder (13.13).
std::string case_source(const SmallCaseLine& line, const std::filesystem::path& file) {
  return kernels::case_source(line.key, file);
}

VectorFile read_vector(const InputOpener& files, const std::filesystem::path& folder,
                       const SmallCaseLine& line, const std::filesystem::path& file,
                       KeptValues kept) {
  const auto in = files.open(folder / file);
  return read_vector_file(*in, case_source(line, file), kept);
}

void expect_vector(const SmallCaseLine& line, const std::filesystem::path& file,
                   const VectorFile& vector, VectorKind kind, index_t length) {
  const std::string source = case_source(line, file);
  if (vector.kind != kind) {
    throw InputError(source, PositionKind::line, 1,
                     "the kind is '" + std::string(vector_kind_name(vector.kind)) +
                         "'; the semiring " + line.semiring + " needs '" +
                         std::string(vector_kind_name(kind)) + "'");
  }
  if (vector.length != length) {
    throw InputError(source, PositionKind::line, 1,
                     "the length is " + std::to_string(vector.length) + "; the matrix needs " +
                         std::to_string(length));
  }
}

// An index value of x must fit index_t (13.14: x_type is index_t, or the
// second member of a pair).
void expect_index_range(const SmallCaseLine& line, const VectorFile& x) {
  const int words = vector_kind_words(x.kind);
  for (std::size_t k = 0; k < x.words.size(); ++k) {
    const bool index_word =
        x.kind == VectorKind::integer || (x.kind == VectorKind::int_int && k % 2 == 1);
    const auto value = static_cast<std::int64_t>(x.words[k]);
    if (index_word && (value < -2147483647 - 1 || value > 2147483647)) {
      throw InputError(case_source(line, line.x), PositionKind::line,
                       (k / static_cast<std::size_t>(words)) + 2,
                       "the value " + text::format_int(value) + " is outside the range of index_t");
    }
  }
}

}  // namespace

SmallCaseIndex read_small_case_index(const InputOpener& files,
                                     const std::filesystem::path& folder) {
  IndexLines lines(files, folder, small_case_folder);
  SmallCaseIndex index;
  index.seed = lines.seed();
  while (lines.next_case()) {
    SmallCaseLine line = parse_case_line(lines);
    lines.add_key(line.key);
    index.cases.push_back(std::move(line));
  }
  return index;
}

SmallCaseData read_small_case(const InputOpener& files, const std::filesystem::path& folder,
                              const SmallCaseLine& line) {
  const TestSemiringInfo* semiring = find_test_semiring(line.semiring);
  if (semiring == nullptr || !is_mask_key(line.mask)) {
    throw InputError(index_name, "the case '" + line.key + "' has an unknown semiring or mask");
  }
  SmallCaseData data;
  {
    const auto in = files.open(folder / line.matrix);
    data.matrix = read_matrix_market_matrix(*in, case_source(line, line.matrix));
  }
  const index_t rows = data.matrix.rows();
  const index_t cols = data.matrix.cols();

  VectorFile x = read_vector(files, folder, line, line.x, KeptValues::refuse);
  expect_vector(line, line.x, x, x_kind_of(*semiring), cols);
  expect_index_range(line, x);
  data.x = std::move(x.words);

  if (!line.mask_file.empty()) {
    const VectorFile mask = read_vector(files, folder, line, line.mask_file, KeptValues::refuse);
    expect_vector(line, line.mask_file, mask, VectorKind::mask, rows);
    data.mask.reserve(mask.words.size());
    for (const std::uint64_t word : mask.words) {
      data.mask.push_back(static_cast<mask_t>(word));
    }
  }

  VectorFile expected = read_vector(files, folder, line, line.expected, KeptValues::allow);
  expect_vector(line, line.expected, expected, vector_kind_of(semiring->kind), rows);
  for (std::size_t i = 0; i < static_cast<std::size_t>(rows); ++i) {
    const bool masked_out = !data.mask.empty() && data.mask[i] == 0;
    const bool kept = !expected.kept.empty() && expected.kept[i] != 0;
    if (kept != masked_out) {
      throw InputError(case_source(line, line.expected), PositionKind::line, i + 2,
                       masked_out ? "row " + std::to_string(i) + " has mask 0 and needs '.'"
                                  : "row " + std::to_string(i) + " is checked and cannot be '.'");
    }
  }
  data.expected = std::move(expected.words);
  return data;
}

}  // namespace sagmal::spmv
