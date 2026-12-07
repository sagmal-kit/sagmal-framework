// The reader of the small public K2 cases (docs/architecture.md, 15.6.1 to
// 15.6.3). The shared code of case_index.hpp reads lines 1 to 3 and applies
// the line, path and key rules (13.21, DI 22); this file reads and checks the
// K2 fields.

#include "sagmal/kernels/internal/spgemm_small_cases.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/kernels/internal/case_index.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"

namespace sagmal::spgemm {

namespace {

constexpr std::string_view index_name = kernels::case_index_name;
constexpr std::string_view no_field = kernels::no_field;
constexpr std::size_t case_fields = 8;

using IndexLines = kernels::CaseIndexReader;

std::string size_text(index_t rows, index_t cols) {
  return text::format_int(rows) + " x " + text::format_int(cols);
}

// The field <products or ->: the masked products of the case (DC9.1-1).
std::optional<offset_t> parse_products(const IndexLines& lines, const SmallCaseLine& line,
                                       std::string_view field) {
  if (field == no_field) {
    if (line.mask != "none") {
      lines.fail("the mask '" + line.mask + "' needs a products value, not '-'");
    }
    return std::nullopt;
  }
  if (line.mask == "none") {
    lines.fail("the mask 'none' has no products value; write '-'");
  }
  const auto parsed = text::parse_int64(field);
  if (!parsed.ok() || parsed.value < 0) {
    lines.fail("the products value " + text::quoted(field) +
               " is not an integer from 0 to 2^63 - 1");
  }
  return parsed.value;
}

SmallCaseLine parse_case_line(const IndexLines& lines) {
  const auto& f = lines.fields();
  if (f.size() != case_fields) {
    lines.fail(
        "expected 8 fields '<key> <p_semiring> <p_mask> <a> <b> <mask or -> <expected> "
        "<products or ->', found " +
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
  line.a = lines.case_path(f[3], "a");
  line.b = lines.case_path(f[4], "b");
  if (f[5] == no_field) {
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
  line.products = parse_products(lines, line, f[7]);
  return line;
}

// The input of a key: the part before the first '/' (check_key holds).
std::string input_of(const std::string& key) { return key.substr(0, key.find('/')); }

CsrMatrix<weight_t> read_input_matrix(const InputOpener& files, const std::filesystem::path& folder,
                                      const SmallCaseLine& line,
                                      const std::filesystem::path& file) {
  const auto in = files.open(folder / file);
  return read_matrix_market_matrix(*in, kernels::case_source(line.key, file));
}

// A mask or expected file of the case: the size rows(A) x cols(B).
MatrixFile read_result_matrix(const InputOpener& files, const std::filesystem::path& folder,
                              const SmallCaseLine& line, const std::filesystem::path& file,
                              index_t rows, index_t cols) {
  const std::string source = kernels::case_source(line.key, file);
  MatrixFile matrix;
  {
    const auto in = files.open(folder / file);
    // '.' is read here and refused below with a K2 text (15.6.3).
    matrix = read_matrix_file(*in, source, KeptValues::allow);
  }
  if (matrix.rows != rows || matrix.cols != cols) {
    throw InputError(source, PositionKind::line, 1,
                     "the size is " + size_text(matrix.rows, matrix.cols) + "; the case needs " +
                         size_text(rows, cols) + " (rows of A x columns of B)");
  }
  return matrix;
}

void expect_kind(const SmallCaseLine& line, const std::filesystem::path& file,
                 const MatrixFile& matrix, std::optional<VectorKind> kind) {
  if (matrix.kind != kind) {
    const std::string who =
        kind.has_value() ? "the semiring " + line.semiring + " needs" : "a mask file needs";
    throw InputError(kernels::case_source(line.key, file), PositionKind::line, 1,
                     "the kind is '" + std::string(matrix_kind_name(matrix.kind)) + "'; " + who +
                         " '" + std::string(matrix_kind_name(kind)) + "'");
  }
}

// An expected file of K2 has a value for each entry: '.' is valid only in a
// full-result file (15.6.2, 15.6.3).
void expect_no_kept(const SmallCaseLine& line, const MatrixFile& expected) {
  for (std::size_t k = 0; k < expected.kept.size(); ++k) {
    if (expected.kept[k] != 0) {
      throw InputError(kernels::case_source(line.key, line.expected), PositionKind::line, k + 2,
                       "the value '.' is not valid in an expected file of K2; it is valid only "
                       "in a result file");
    }
  }
}

// The positions of a masked expected file are those of the mask (15.6.3).
void expect_mask_positions(const SmallCaseLine& line, const MatrixFile& expected,
                           const CsrMatrix<pattern_t>& mask) {
  const std::string source = kernels::case_source(line.key, line.expected);
  const std::span<const offset_t> m_ptr = mask.row_ptr();
  const std::span<const index_t> m_col = mask.col_idx();
  // Entry k of each file, in CSR order: the row of k is found by a walk
  // over row_ptr.
  const auto advance_row = [](std::span<const offset_t> row_ptr, std::size_t k, std::size_t& row) {
    while (static_cast<std::size_t>(row_ptr[row + 1]) <= k) {
      ++row;
    }
  };
  const std::size_t common = std::min(expected.col_idx.size(), m_col.size());
  std::size_t e_row = 0;
  std::size_t m_row = 0;
  for (std::size_t k = 0; k < common; ++k) {
    advance_row(expected.row_ptr, k, e_row);
    advance_row(m_ptr, k, m_row);
    if (e_row != m_row || expected.col_idx[k] != m_col[k]) {
      throw InputError(source, PositionKind::line, k + 2,
                       "the entry (" + std::to_string(e_row) + ", " +
                           text::format_int(expected.col_idx[k]) + ") is not the entry (" +
                           std::to_string(m_row) + ", " + text::format_int(m_col[k]) +
                           ") of the mask");
    }
  }
  if (expected.col_idx.size() != m_col.size()) {
    throw InputError(source, PositionKind::line, 1,
                     "the file has " + std::to_string(expected.col_idx.size()) +
                         " entries; the mask has " + std::to_string(m_col.size()));
  }
}

}  // namespace

SmallCaseIndex read_small_case_index(const InputOpener& files,
                                     const std::filesystem::path& folder) {
  IndexLines lines(files, folder, small_case_folder);
  SmallCaseIndex index;
  index.seed = lines.seed();
  // The products value of each input and mask (one value for each pair).
  std::map<std::string, std::pair<offset_t, std::string>, std::less<>> products;
  while (lines.next_case()) {
    SmallCaseLine line = parse_case_line(lines);
    lines.add_key(line.key);
    if (line.products.has_value()) {
      const std::string pair = input_of(line.key) + "/" + line.mask;
      const auto [it, added] = products.emplace(pair, std::make_pair(*line.products, line.key));
      if (!added && it->second.first != *line.products) {
        lines.fail("the products value " + text::format_int(*line.products) + " differs from " +
                   text::format_int(it->second.first) + " of the case '" + it->second.second +
                   "' with the same input and mask");
      }
    }
    index.cases.push_back(std::move(line));
  }
  return index;
}

SmallCaseData read_small_case(const InputOpener& files, const std::filesystem::path& folder,
                              const SmallCaseLine& line) {
  const TestSemiringInfo* semiring = find_test_semiring(line.semiring);
  if (semiring == nullptr || !is_mask_key(line.mask) ||
      (line.mask == "none") != line.mask_file.empty()) {
    throw InputError(index_name, "the case '" + line.key + "' has an unknown semiring or mask");
  }
  SmallCaseData data;
  data.a = read_input_matrix(files, folder, line, line.a);
  data.b = line.b == line.a ? data.a : read_input_matrix(files, folder, line, line.b);
  if (data.a.cols() != data.b.rows()) {
    throw InputError(kernels::case_source(line.key, line.b),
                     "B has " + text::format_int(data.b.rows()) + " rows; A has " +
                         text::format_int(data.a.cols()) +
                         " columns, so the product A times B does not exist");
  }
  const index_t rows = data.a.rows();
  const index_t cols = data.b.cols();

  if (!line.mask_file.empty()) {
    MatrixFile mask = read_result_matrix(files, folder, line, line.mask_file, rows, cols);
    expect_kind(line, line.mask_file, mask, std::nullopt);
    // The reader checked the order and the range, so the matrix is valid.
    data.mask.emplace(rows, cols, std::move(mask.row_ptr), std::move(mask.col_idx));
  }

  data.expected = read_result_matrix(files, folder, line, line.expected, rows, cols);
  expect_kind(line, line.expected, data.expected, kernels::vector_kind_of(semiring->kind));
  expect_no_kept(line, data.expected);
  if (data.mask.has_value()) {
    expect_mask_positions(line, data.expected, *data.mask);
  }
  return data;
}

}  // namespace sagmal::spgemm
