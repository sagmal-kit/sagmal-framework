// The reader of Matrix Market files (docs/architecture.md, 12.3 and 13.21). The
// reader does no file I/O. It reads lines from a stream.

#include "sagmal/core/internal/matrix_market.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {
namespace {

constexpr std::int64_t max_dimension = 2147483647;           // 2^31 - 1
constexpr std::int64_t max_entries = std::int64_t{1} << 62;  // 2^62
constexpr std::int64_t max_exact_integer = std::int64_t{1} << 53;
constexpr std::int64_t max_reserved_entries = std::int64_t{1} << 20;
// The rows are limited by the entries: at most 2^20 + 16 for each entry. Thus
// a short file cannot make normalize ask for much memory (8 bytes for each
// row). The suite graphs are connected and far below this limit.
constexpr std::int64_t free_rows = std::int64_t{1} << 20;
constexpr std::int64_t rows_for_each_entry = 16;

enum class Field : std::uint8_t { pattern, integer, real };

struct Header {
  Field field = Field::pattern;
  bool symmetric = false;
};

struct Size {
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::int64_t entries = 0;
};

// A graph is square (12.3). The matrix of a small kernel case can have other
// shapes (13.21).
enum class Shape : std::uint8_t { graph, matrix };

// One entry of a case matrix, with its line for the messages.
struct MatrixEntry {
  index_t row = 0;
  index_t col = 0;
  weight_t value = 0.0;
  std::uint64_t line = 0;
};

std::string lower_case(std::string_view word) {
  std::string result(word);
  std::transform(result.begin(), result.end(), result.begin(), [](char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
  });
  return result;
}

std::string_view field_name(Field field) {
  switch (field) {
    case Field::pattern:
      return "pattern";
    case Field::integer:
      return "integer";
    case Field::real:
      return "real";
  }
  return "pattern";
}

class Reader {
 public:
  Reader(std::istream& in, std::string_view source, ValueCheck check, Shape shape)
      : lines_(in, std::string(source)), source_(source), check_(check), shape_(shape) {}

  EntryList read() {
    const Header header = read_header();
    const Size size = read_size_line(header);
    EntryList list;
    list.vertices = static_cast<index_t>(size.rows);
    list.lower_triangle = header.symmetric;
    const auto reserved = static_cast<std::size_t>(std::min(size.entries, max_reserved_entries));
    list.rows.reserve(reserved);
    list.cols.reserve(reserved);
    if (header.field != Field::pattern) {
      list.values.reserve(reserved);
    }
    std::int64_t count = 0;
    while (next_content_line()) {
      if (count == size.entries) {
        fail("more entries than the size line states (" + text::format_int(size.entries) + ")");
      }
      read_entry(header, size, list);
      ++count;
    }
    if (count < size.entries) {
      fail_after_end("the file ends after " + text::format_int(count) + " of " +
                     text::format_int(size.entries) + " entries");
    }
    return list;
  }

  // The matrix of a small kernel case (13.21).
  CsrMatrix<weight_t> read_matrix() {
    const Header header = read_header();
    if (header.field == Field::pattern) {
      fail(
          "field 'pattern' has no values; the matrix of a kernel case needs the field integer "
          "or real");
    }
    const Size size = read_size_line(header);
    EntryList list;
    std::vector<std::uint64_t> lines;
    std::int64_t count = 0;
    while (next_content_line()) {
      if (count == size.entries) {
        fail("more entries than the size line states (" + text::format_int(size.entries) + ")");
      }
      read_entry(header, size, list);
      lines.push_back(lines_.number());
      ++count;
    }
    if (count < size.entries) {
      fail_after_end("the file ends after " + text::format_int(count) + " of " +
                     text::format_int(size.entries) + " entries");
    }
    std::vector<MatrixEntry> entries;
    entries.reserve(list.rows.size() * (header.symmetric ? 2 : 1));
    for (std::size_t k = 0; k < list.rows.size(); ++k) {
      entries.push_back(MatrixEntry{list.rows[k], list.cols[k], list.values[k], lines[k]});
      if (header.symmetric && list.rows[k] != list.cols[k]) {
        entries.push_back(MatrixEntry{list.cols[k], list.rows[k], list.values[k], lines[k]});
      }
    }
    return build_matrix(size, std::move(entries));
  }

 private:
  [[noreturn]] void fail(const std::string& reason) const {
    throw InputError(source_, PositionKind::line, lines_.number(), reason);
  }

  [[noreturn]] void fail_after_end(const std::string& reason) const {
    throw InputError(source_, PositionKind::line, lines_.number() + 1, reason);
  }

  // Reads the next line and checks it for control bytes.
  bool next_line() { return lines_.next(); }

  // Reads the next line that is not a comment and not blank. The fields of
  // the line are in lines_.fields().
  bool next_content_line() {
    while (next_line()) {
      if (!lines_.fields().empty() && lines_.fields().front().front() != '%') {
        return true;
      }
    }
    return false;
  }

  Header read_header() {
    if (!next_line()) {
      fail_after_end("the file is empty");
    }
    if (lines_.fields().empty() || lines_.fields().front() != "%%MatrixMarket") {
      fail("missing header '%%MatrixMarket'");
    }
    if (lines_.fields().size() != 5) {
      fail("the header has " + text::format_uint(lines_.fields().size()) + " fields, expected 5");
    }
    if (lower_case(lines_.fields()[1]) != "matrix") {
      fail("object " + text::quoted(lines_.fields()[1]) + " is not supported (supported: matrix)");
    }
    if (lower_case(lines_.fields()[2]) != "coordinate") {
      fail("format " + text::quoted(lines_.fields()[2]) +
           " is not supported (supported: coordinate)");
    }
    Header header;
    const std::string field = lower_case(lines_.fields()[3]);
    if (field == "pattern") {
      header.field = Field::pattern;
    } else if (field == "integer") {
      header.field = Field::integer;
    } else if (field == "real") {
      header.field = Field::real;
    } else {
      fail("field " + text::quoted(lines_.fields()[3]) +
           " is not supported (supported: pattern, integer, real)");
    }
    const std::string symmetry = lower_case(lines_.fields()[4]);
    if (symmetry != "general" && symmetry != "symmetric") {
      fail("symmetry " + text::quoted(lines_.fields()[4]) +
           " is not supported (supported: general, symmetric)");
    }
    header.symmetric = symmetry == "symmetric";
    return header;
  }

  // Sorts the entries and refuses an entry that occurs two times. The
  // message names the line of the second one.
  [[nodiscard]] CsrMatrix<weight_t> build_matrix(const Size& size,
                                                 std::vector<MatrixEntry> entries) const {
    std::sort(entries.begin(), entries.end(), [](const MatrixEntry& a, const MatrixEntry& b) {
      if (a.row != b.row) {
        return a.row < b.row;
      }
      if (a.col != b.col) {
        return a.col < b.col;
      }
      return a.line < b.line;
    });
    const auto rows = static_cast<std::size_t>(size.rows);
    std::vector<offset_t> row_ptr(rows + 1, 0);
    std::vector<index_t> col_idx;
    std::vector<weight_t> values;
    col_idx.reserve(entries.size());
    values.reserve(entries.size());
    for (std::size_t k = 0; k < entries.size(); ++k) {
      const MatrixEntry& entry = entries[k];
      if (k > 0 && entries[k - 1].row == entry.row && entries[k - 1].col == entry.col) {
        throw InputError(source_, PositionKind::line, std::max(entry.line, entries[k - 1].line),
                         "entry (" + text::format_int(entry.row + 1) + ", " +
                             text::format_int(entry.col + 1) + ") occurs two times");
      }
      ++row_ptr[static_cast<std::size_t>(entry.row) + 1];
      col_idx.push_back(entry.col);
      values.push_back(entry.value);
    }
    for (std::size_t i = 0; i < rows; ++i) {
      row_ptr[i + 1] += row_ptr[i];
    }
    return {static_cast<index_t>(size.rows), static_cast<index_t>(size.cols), std::move(row_ptr),
            std::move(col_idx), std::move(values)};
  }

  Size read_size_line(const Header& header) {
    if (!next_content_line()) {
      fail_after_end("the file ends before the size line");
    }
    if (lines_.fields().size() != 3) {
      fail("the size line has " + text::format_uint(lines_.fields().size()) +
           " fields, expected 3");
    }
    constexpr std::array<std::string_view, 3> names{"rows", "columns", "entries"};
    std::array<std::int64_t, 3> values{};
    for (std::size_t k = 0; k < names.size(); ++k) {
      const auto parsed = text::parse_int64(lines_.fields()[k]);
      if (!parsed.ok()) {
        fail(std::string(names[k]) + " " + text::quoted(lines_.fields()[k]) + " is not an integer");
      }
      values[k] = parsed.value;
    }
    for (std::size_t k = 0; k < names.size(); ++k) {
      if (values[k] < 0) {
        fail(std::string(names[k]) + " " + text::format_int(values[k]) + " is negative");
      }
    }
    for (std::size_t k = 0; k < 2; ++k) {
      if (values[k] > max_dimension) {
        fail(text::format_int(values[k]) + " " + std::string(names[k]) + "; the limit is " +
             text::format_int(max_dimension));
      }
    }
    if (values[2] > max_entries) {
      fail(text::format_int(values[2]) + " entries; the limit is " + text::format_int(max_entries));
    }
    if (values[0] != values[1]) {
      if (shape_ == Shape::graph) {
        fail("a graph must be square: " + text::format_int(values[0]) + " rows, " +
             text::format_int(values[1]) + " columns");
      }
      if (header.symmetric) {
        fail("a symmetric matrix must be square: " + text::format_int(values[0]) + " rows, " +
             text::format_int(values[1]) + " columns");
      }
    }
    // Above this number of entries, the limit is larger than max_dimension.
    if (values[2] < max_dimension / rows_for_each_entry) {
      const std::int64_t row_limit = free_rows + rows_for_each_entry * values[2];
      if (values[0] > row_limit) {
        fail(text::format_int(values[0]) + " rows for an entry count of " +
             text::format_int(values[2]) + "; the limit is " + text::format_int(row_limit) +
             " rows (2^20 and 16 for each entry)");
      }
    }
    return Size{values[0], values[1], values[2]};
  }

  [[nodiscard]] std::int64_t read_index(std::string_view token, std::string_view name,
                                        std::int64_t rows) const {
    const auto parsed = text::parse_int64(token);
    if (!parsed.ok()) {
      fail(std::string(name) + " index " + text::quoted(token) + " is not an integer");
    }
    if (parsed.value < 1 || parsed.value > rows) {
      fail(std::string(name) + " index " + text::format_int(parsed.value) + " is out of range 1.." +
           text::format_int(rows));
    }
    return parsed.value;
  }

  [[nodiscard]] double read_integer_value(std::string_view token) const {
    const auto parsed = text::parse_int64(token);
    if (parsed.status == text::ParseStatus::syntax) {
      fail("value " + text::quoted(token) + " is not an integer");
    }
    if (parsed.status == text::ParseStatus::range || parsed.value > max_exact_integer ||
        parsed.value < -max_exact_integer) {
      const std::string shown = parsed.ok() ? text::format_int(parsed.value) : std::string(token);
      fail("integer value " + shown + " has no exact double (limit 2^53)");
    }
    const auto value = static_cast<double>(parsed.value);
    if (check_ == ValueCheck::weight) {
      const std::string error = weight_error(value);
      if (!error.empty()) {
        fail(error);
      }
    }
    return value;
  }

  [[nodiscard]] double read_real_value(std::string_view token) const {
    const auto parsed = text::parse_real(token);
    if (parsed.status == text::ParseStatus::syntax) {
      fail("value " + text::quoted(token) + " is not a decimal number");
    }
    if (parsed.status == text::ParseStatus::range) {
      fail("value " + text::quoted(token) + " is out of the range of double");
    }
    if (check_ == ValueCheck::weight) {
      const std::string error = weight_error(parsed.value);
      if (!error.empty()) {
        fail(error);
      }
    }
    return parsed.value;
  }

  void read_entry(const Header& header, const Size& size, EntryList& list) const {
    const std::size_t expected = header.field == Field::pattern ? 2 : 3;
    if (lines_.fields().size() != expected) {
      fail("the entry has " + text::format_uint(lines_.fields().size()) + " fields, expected " +
           text::format_uint(expected) + " for field '" + std::string(field_name(header.field)) +
           "'");
    }
    const std::int64_t i = read_index(lines_.fields()[0], "row", size.rows);
    const std::int64_t j = read_index(lines_.fields()[1], "column", size.cols);
    if (header.symmetric && i < j) {
      fail("entry (" + text::format_int(i) + ", " + text::format_int(j) +
           ") is above the diagonal; a symmetric file stores only the lower triangle");
    }
    if (header.field == Field::integer) {
      list.values.push_back(read_integer_value(lines_.fields()[2]));
    } else if (header.field == Field::real) {
      list.values.push_back(read_real_value(lines_.fields()[2]));
    }
    list.rows.push_back(static_cast<index_t>(i - 1));
    list.cols.push_back(static_cast<index_t>(j - 1));
  }

  text::FieldLineReader lines_;
  std::string_view source_;
  ValueCheck check_;
  Shape shape_;
};

}  // namespace

EntryList read_matrix_market(std::istream& in, std::string_view source, ValueCheck check) {
  Reader reader(in, source, check, Shape::graph);
  return reader.read();
}

CsrMatrix<weight_t> read_matrix_market_matrix(std::istream& in, std::string_view source) {
  Reader reader(in, source, ValueCheck::weight, Shape::matrix);
  return reader.read_matrix();
}

}  // namespace sagmal
