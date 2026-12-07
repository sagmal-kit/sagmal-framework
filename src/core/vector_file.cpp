// The vector file, format version 1 (docs/architecture.md, 13.21). The line
// rules are those of the reference data file (12.2).

#include "sagmal/core/internal/vector_file.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <istream>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

namespace {

constexpr std::string_view magic = "sagmal-vector";
constexpr std::string_view matrix_magic = "sagmal-matrix";
constexpr std::string_view pattern_name = "pattern";
constexpr std::string_view kept_text = ".";
constexpr std::int64_t max_length = 2147483647;  // 2^31 - 1, the range of index_t
constexpr std::int64_t max_reserved = std::int64_t{1} << 20;
constexpr std::int64_t max_mask = 255;
constexpr std::array<std::string_view, 5> kind_names{"real", "int", "int-int", "real-int", "mask"};

// The number of the value fields of one entry: one, or two for a pair.
std::size_t value_fields(VectorKind kind) noexcept {
  return static_cast<std::size_t>(vector_kind_words(kind));
}

// Whether the value field `k` of an entry of the kind is a real.
bool real_field(VectorKind kind, std::size_t k) noexcept {
  return kind == VectorKind::real || (kind == VectorKind::real_int && k == 0);
}

// The lines of a vector or matrix file with the line rules of 12.2, and the
// messages with the line number.
class FileLines {
 public:
  FileLines(std::istream& in, std::string_view source)
      : lines_(in, std::string(source)), source_(source) {}

  [[noreturn]] void fail(const std::string& reason) const {
    throw InputError(source_, PositionKind::line, lines_.number(), reason);
  }

  [[noreturn]] void fail_after_end(const std::string& reason) const {
    throw InputError(source_, PositionKind::line, lines_.number() + 1, reason);
  }

  bool next_line() { return lines_.next(); }

  // The next line that is not a comment and not blank.
  bool next_content_line() {
    while (next_line()) {
      if (!lines_.fields().empty() && lines_.fields().front().front() != '#') {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] const std::vector<std::string_view>& fields() const noexcept {
    return lines_.fields();
  }

  // The word of the value field `k` of an entry of the kind (13.19).
  [[nodiscard]] std::uint64_t read_word(VectorKind kind, std::size_t k,
                                        std::string_view token) const {
    if (real_field(kind, k)) {
      const auto parsed = text::parse_real(token);
      if (parsed.status == text::ParseStatus::syntax) {
        fail("value " + text::quoted(token) + " is not a real number");
      }
      if (parsed.status == text::ParseStatus::range) {
        fail("value " + text::quoted(token) + " is out of the range of double");
      }
      return canonical_bits(parsed.value);
    }
    const auto parsed = text::parse_int64(token);
    if (parsed.status == text::ParseStatus::syntax) {
      fail("value " + text::quoted(token) + " is not an integer");
    }
    if (parsed.status == text::ParseStatus::range) {
      fail("value " + text::quoted(token) + " is out of the range of int64");
    }
    if (kind == VectorKind::mask && (parsed.value < 0 || parsed.value > max_mask)) {
      fail("mask value " + text::format_int(parsed.value) + " is not an integer from 0 to 255");
    }
    return static_cast<std::uint64_t>(parsed.value);
  }

  // A size field of a header line: an integer from 0 to max_length.
  [[nodiscard]] index_t read_size(std::string_view what, std::string_view token) const {
    const auto parsed = text::parse_int64(token);
    if (!parsed.ok() || parsed.value < 0 || parsed.value > max_length) {
      fail(std::string(what) + " " + text::quoted(token) + " is not an integer from 0 to " +
           text::format_int(max_length));
    }
    return static_cast<index_t>(parsed.value);
  }

 private:
  text::FieldLineReader lines_;
  std::string_view source_;
};

class Reader {
 public:
  Reader(std::istream& in, std::string_view source, KeptValues kept)
      : lines_(in, source), kept_(kept) {}

  VectorFile read() {
    VectorFile file;
    read_header(file);
    const std::size_t width = value_fields(file.kind);
    const auto reserved =
        static_cast<std::size_t>(std::min<std::int64_t>(file.length, max_reserved));
    file.words.reserve(reserved * width);
    file.kept.reserve(reserved);
    std::int64_t count = 0;
    while (lines_.next_content_line()) {
      read_entry(file, count, width);
      ++count;
    }
    if (count < file.length) {
      lines_.fail_after_end("the file ends after " + text::format_int(count) + " of " +
                            text::format_int(file.length) + " entries; index " +
                            text::format_int(count) + " is missing");
    }
    return file;
  }

 private:
  void read_header(VectorFile& file) {
    if (!lines_.next_line()) {
      lines_.fail_after_end("the file is empty; 'sagmal-vector 1' is expected");
    }
    const auto& f = lines_.fields();
    if (f.size() >= 2 && f[0] == magic && f[1] != "1") {
      lines_.fail("format version " + text::ascii_only(f[1]) +
                  " is not supported (this reader: 1)");
    }
    if (f.size() != 4 || f[0] != magic) {
      lines_.fail("the first line must be 'sagmal-vector 1 <kind> <length>'");
    }
    const auto kind = vector_kind_from_name(f[2]);
    if (!kind.has_value()) {
      lines_.fail("unknown kind " + text::quoted(f[2]) +
                  "; use real, int, int-int, real-int or mask");
    }
    file.kind = *kind;
    file.length = lines_.read_size("length", f[3]);
  }

  void read_entry(VectorFile& file, std::int64_t expected, std::size_t width) {
    const auto& f = lines_.fields();
    const auto index = text::parse_int64(f.front());
    if (!index.ok()) {
      lines_.fail("index " + text::quoted(f.front()) + " is not an integer");
    }
    if (expected >= file.length) {
      lines_.fail("the file has more entries than its length " + text::format_int(file.length));
    }
    if (index.value != expected) {
      if (index.value == expected - 1) {
        lines_.fail("index " + text::format_int(index.value) + " occurs two times");
      }
      if (index.value < expected) {
        lines_.fail("index " + text::format_int(index.value) + " is not in ascending order");
      }
      lines_.fail("index " + text::format_int(expected) + " is missing");
    }
    if (f.size() == 2 && f[1] == kept_text) {
      if (kept_ == KeptValues::refuse) {
        lines_.fail("the value '.' is valid only in an expected file or a result file");
      }
      file.words.insert(file.words.end(), width, 0);
      file.kept.push_back(1);
      return;
    }
    if (f.size() != 1 + width) {
      lines_.fail("the entry has " + text::format_uint(f.size()) + " fields, expected " +
                  text::format_uint(1 + width) + " for the kind '" +
                  std::string(vector_kind_name(file.kind)) + "'");
    }
    for (std::size_t k = 0; k < width; ++k) {
      file.words.push_back(lines_.read_word(file.kind, k, f[1 + k]));
    }
    file.kept.push_back(0);
  }

  FileLines lines_;
  KeptValues kept_;
};

// The reader of a matrix file (architecture 15.6.2).
class MatrixReader {
 public:
  MatrixReader(std::istream& in, std::string_view source, KeptValues kept)
      : lines_(in, source), kept_(kept) {}

  MatrixFile read() {
    MatrixFile file;
    read_header(file);
    file.row_ptr.reserve(static_cast<std::size_t>(
        std::min<std::int64_t>(std::int64_t{file.rows} + 1, max_reserved)));
    file.row_ptr.push_back(0);
    while (lines_.next_content_line()) {
      read_entry(file);
    }
    const auto ends = static_cast<std::size_t>(file.rows) + 1;
    file.row_ptr.resize(ends, static_cast<offset_t>(file.col_idx.size()));
    return file;
  }

 private:
  void read_header(MatrixFile& file) {
    if (!lines_.next_line()) {
      lines_.fail_after_end("the file is empty; 'sagmal-matrix 1' is expected");
    }
    const auto& f = lines_.fields();
    if (f.size() >= 2 && f[0] == matrix_magic && f[1] != "1") {
      lines_.fail("format version " + text::ascii_only(f[1]) +
                  " is not supported (this reader: 1)");
    }
    if (f.size() != 5 || f[0] != matrix_magic) {
      lines_.fail("the first line must be 'sagmal-matrix 1 <kind> <rows> <cols>'");
    }
    if (f[2] == "real") {
      file.kind = VectorKind::real;
    } else if (f[2] == "int") {
      file.kind = VectorKind::integer;
    } else if (f[2] != pattern_name) {
      lines_.fail("unknown kind " + text::quoted(f[2]) + "; use real, int or pattern");
    }
    file.rows = lines_.read_size("rows", f[3]);
    file.cols = lines_.read_size("cols", f[4]);
  }

  // The row or the column of an entry: an integer.
  [[nodiscard]] std::int64_t read_index(std::string_view what, std::string_view token) const {
    const auto parsed = text::parse_int64(token);
    if (!parsed.ok()) {
      lines_.fail(std::string(what) + " " + text::quoted(token) + " is not an integer");
    }
    return parsed.value;
  }

  void read_entry(MatrixFile& file) {
    const auto& f = lines_.fields();
    const bool pattern = !file.kind.has_value();
    const bool dot = !pattern && f.size() == 3 && f[2] == kept_text;
    const std::size_t expected_fields = pattern ? 2 : 3;
    if (f.size() != expected_fields) {
      lines_.fail("the entry has " + text::format_uint(f.size()) + " fields, expected " +
                  text::format_uint(expected_fields) + " for the kind '" +
                  std::string(matrix_kind_name(file.kind)) + "'");
    }
    const std::int64_t row = read_index("row", f[0]);
    const std::int64_t col = read_index("column", f[1]);
    const std::string pair = "(" + text::format_int(row) + ", " + text::format_int(col) + ")";
    if (row < 0 || row >= file.rows || col < 0 || col >= file.cols) {
      lines_.fail("entry " + pair + " is outside the matrix of " + text::format_int(file.rows) +
                  " rows and " + text::format_int(file.cols) + " columns");
    }
    if (!file.col_idx.empty()) {
      const auto last_row = static_cast<std::int64_t>(file.row_ptr.size()) - 1;
      const std::int64_t last_col = file.col_idx.back();
      if (row == last_row && col == last_col) {
        lines_.fail("entry " + pair + " occurs two times");
      }
      if (row < last_row || (row == last_row && col < last_col)) {
        lines_.fail("entry " + pair + " is not after (" + text::format_int(last_row) + ", " +
                    text::format_int(last_col) + ")");
      }
    }
    // Close the rows before `row`: row_ptr then has row + 1 entries.
    file.row_ptr.resize(static_cast<std::size_t>(row) + 1,
                        static_cast<offset_t>(file.col_idx.size()));
    file.col_idx.push_back(static_cast<index_t>(col));
    if (pattern) {
      return;
    }
    if (dot) {
      if (kept_ == KeptValues::refuse) {
        lines_.fail("the value '.' is valid only in an expected file or a result file");
      }
      file.words.push_back(0);
      file.kept.push_back(1);
      return;
    }
    file.words.push_back(lines_.read_word(*file.kind, 0, f[2]));
    file.kept.push_back(0);
  }

  FileLines lines_;
  KeptValues kept_;
};

void append_word(std::string& line, VectorKind kind, std::size_t k, std::uint64_t word) {
  if (real_field(kind, k)) {
    const double value = double_of_bits(word);
    line += value == 0.0 ? "0" : text::format_real_shortest(value);
  } else {
    line += text::format_int(static_cast<std::int64_t>(word));
  }
}

// The number of entries of a vector that write_vector_file can write. It
// refuses a call that no valid file can hold: words that do not fill the
// last entry, kept flags of another length, too many entries, or a mask
// value above max_mask.
std::size_t checked_length(const VectorView& values, std::size_t width) {
  if (values.words.size() % width != 0) {
    throw std::invalid_argument("write_vector_file: " + std::to_string(values.words.size()) +
                                " words for the kind " +
                                std::string(vector_kind_name(values.kind)));
  }
  const std::size_t length = values.words.size() / width;
  if (!values.kept.empty() && values.kept.size() != length) {
    throw std::invalid_argument("write_vector_file: " + std::to_string(values.kept.size()) +
                                " kept flags for " + std::to_string(length) + " entries");
  }
  if (length > static_cast<std::size_t>(max_length)) {
    throw std::invalid_argument("write_vector_file: " + std::to_string(length) + " entries");
  }
  if (values.kind == VectorKind::mask) {
    for (std::size_t i = 0; i < length; ++i) {
      if ((values.kept.empty() || values.kept[i] == 0) &&
          values.words[i] > static_cast<std::uint64_t>(max_mask)) {
        throw std::invalid_argument("write_vector_file: mask value " +
                                    std::to_string(values.words[i]) + " at index " +
                                    std::to_string(i));
      }
    }
  }
  return length;
}

// The number of entries of a matrix view that write_matrix_file can write.
// It refuses a view that no valid file can hold.
std::size_t checked_entries(const MatrixView& m) {
  const std::string what = "write_matrix_file: ";
  if (m.kind.has_value() && *m.kind != VectorKind::real && *m.kind != VectorKind::integer) {
    throw std::invalid_argument(what + "the kind " + std::string(vector_kind_name(*m.kind)) +
                                " is not real, int or pattern");
  }
  if (m.rows < 0 || m.cols < 0) {
    throw std::invalid_argument(what + std::to_string(m.rows) + " rows and " +
                                std::to_string(m.cols) + " columns");
  }
  if (m.row_ptr.size() != static_cast<std::size_t>(m.rows) + 1 || m.row_ptr.front() != 0) {
    throw std::invalid_argument(what + "row_ptr does not fit " + std::to_string(m.rows) + " rows");
  }
  for (std::size_t i = 1; i < m.row_ptr.size(); ++i) {
    if (m.row_ptr[i] < m.row_ptr[i - 1]) {
      throw std::invalid_argument(what + "row_ptr decreases at row " + std::to_string(i - 1));
    }
  }
  const std::size_t entries = m.col_idx.size();
  if (static_cast<std::uint64_t>(m.row_ptr.back()) != entries) {
    throw std::invalid_argument(what + "row_ptr ends with " + std::to_string(m.row_ptr.back()) +
                                " for " + std::to_string(entries) + " entries");
  }
  const std::size_t words = m.kind.has_value() ? entries : 0;
  if (m.words.size() != words) {
    throw std::invalid_argument(what + std::to_string(m.words.size()) + " words for " +
                                std::to_string(words) + " values");
  }
  if (!m.kept.empty() && m.kept.size() != words) {
    throw std::invalid_argument(what + std::to_string(m.kept.size()) + " kept flags for " +
                                std::to_string(words) + " values");
  }
  return entries;
}

// The header line of a matrix file, with its LF.
std::string matrix_header(const MatrixView& m) {
  return std::string(matrix_magic) + " 1 " + std::string(matrix_kind_name(m.kind)) + " " +
         text::format_int(m.rows) + " " + text::format_int(m.cols) + "\n";
}

// Appends the line of entry k of row i, with its LF.
void append_matrix_line(std::string& buffer, const MatrixView& m, index_t row, std::size_t k) {
  buffer += text::format_int(row);
  buffer += ' ';
  buffer += text::format_int(m.col_idx[k]);
  if (m.kind.has_value()) {
    buffer += ' ';
    if (!m.kept.empty() && m.kept[k] != 0) {
      buffer += kept_text;
    } else {
      append_word(buffer, *m.kind, 0, m.words[k]);
    }
  }
  buffer += '\n';
}

// Calls line(row, k) for each entry k of the view, in row order.
template <class Line>
void for_each_entry(const MatrixView& m, Line&& line) {
  for (index_t row = 0; row < m.rows; ++row) {
    const auto begin = static_cast<std::size_t>(m.row_ptr[static_cast<std::size_t>(row)]);
    const auto end = static_cast<std::size_t>(m.row_ptr[static_cast<std::size_t>(row) + 1]);
    for (std::size_t k = begin; k < end; ++k) {
      line(row, k);
    }
  }
}

}  // namespace

std::string_view vector_kind_name(VectorKind kind) noexcept {
  return kind_names[static_cast<std::size_t>(kind)];
}

std::optional<VectorKind> vector_kind_from_name(std::string_view text) noexcept {
  for (std::size_t k = 0; k < kind_names.size(); ++k) {
    if (kind_names[k] == text) {
      return static_cast<VectorKind>(k);
    }
  }
  return std::nullopt;
}

int vector_kind_words(VectorKind kind) noexcept {
  return kind == VectorKind::int_int || kind == VectorKind::real_int ? 2 : 1;
}

VectorView VectorFile::view() const noexcept { return VectorView{kind, words, kept}; }

VectorFile read_vector_file(std::istream& in, std::string_view source, KeptValues kept) {
  Reader reader(in, source, kept);
  return reader.read();
}

void write_vector_file(std::ostream& out, const VectorView& values, std::string_view target) {
  const std::size_t width = value_fields(values.kind);
  const std::size_t length = checked_length(values, width);
  // Lines are collected in a buffer of about 1 MiB, so a large result needs
  // few writes.
  constexpr std::size_t flush_bytes = std::size_t{1} << 20;
  std::string buffer = std::string(magic) + " 1 " + std::string(vector_kind_name(values.kind)) +
                       " " + text::format_uint(length) + "\n";
  for (std::size_t i = 0; i < length; ++i) {
    buffer += text::format_uint(i);
    buffer += ' ';
    if (!values.kept.empty() && values.kept[i] != 0) {
      buffer += kept_text;
    } else {
      for (std::size_t k = 0; k < width; ++k) {
        if (k > 0) {
          buffer += ' ';
        }
        append_word(buffer, values.kind, k, values.words[i * width + k]);
      }
    }
    buffer += '\n';
    if (buffer.size() >= flush_bytes) {
      out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
      buffer.clear();
    }
  }
  out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
  out.flush();
  if (!out) {
    throw IoError(target, "cannot write the file");
  }
}

std::uint64_t vector_file_size_limit(VectorKind kind, index_t length) noexcept {
  // The longest value text of each kind: a real of 12.4 has at most 24
  // characters ("-2.2250738585072014e-308"), an int64 at most 20.
  constexpr std::uint64_t real_chars = 24;
  constexpr std::uint64_t int_chars = 20;
  std::uint64_t value_chars = 3;  // mask
  switch (kind) {
    case VectorKind::real:
      value_chars = real_chars;
      break;
    case VectorKind::integer:
      value_chars = int_chars;
      break;
    case VectorKind::int_int:
      value_chars = int_chars + 1 + int_chars;
      break;
    case VectorKind::real_int:
      value_chars = real_chars + 1 + int_chars;
      break;
    case VectorKind::mask:
      break;
  }
  constexpr std::uint64_t header = 64;
  constexpr std::uint64_t index_chars = 10;  // 2^31 - 2 has 10 digits
  const std::uint64_t line = index_chars + 1 + value_chars + 1;
  return header + static_cast<std::uint64_t>(std::max<index_t>(length, 0)) * line;
}

std::string_view matrix_kind_name(std::optional<VectorKind> kind) noexcept {
  if (!kind.has_value()) {
    return pattern_name;
  }
  return vector_kind_name(*kind);
}

MatrixView MatrixFile::view() const noexcept {
  return MatrixView{kind, rows, cols, row_ptr, col_idx, words, kept};
}

MatrixFile read_matrix_file(std::istream& in, std::string_view source, KeptValues kept) {
  MatrixReader reader(in, source, kept);
  return reader.read();
}

void write_matrix_file(std::ostream& out, const MatrixView& matrix, std::string_view target) {
  static_cast<void>(checked_entries(matrix));
  // Lines are collected in a buffer of about 1 MiB, as for the vector file.
  constexpr std::size_t flush_bytes = std::size_t{1} << 20;
  std::string buffer = matrix_header(matrix);
  for_each_entry(matrix, [&](index_t row, std::size_t k) {
    append_matrix_line(buffer, matrix, row, k);
    if (buffer.size() >= flush_bytes) {
      out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
      buffer.clear();
    }
  });
  out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
  out.flush();
  if (!out) {
    throw IoError(target, "cannot write the file");
  }
}

std::uint64_t matrix_file_size(const MatrixView& matrix) {
  static_cast<void>(checked_entries(matrix));
  // One pass that adds the length of each line (15.6.5). The lines are made
  // by the code of the writer, so the size is exact.
  std::uint64_t size = matrix_header(matrix).size();
  std::string line;
  for_each_entry(matrix, [&](index_t row, std::size_t k) {
    line.clear();
    append_matrix_line(line, matrix, row, k);
    size += line.size();
  });
  return size;
}

}  // namespace sagmal
