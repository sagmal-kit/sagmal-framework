// The binary graph format .csrbin, version 1 (docs/architecture.md, 12.1).

#include "sagmal/core/internal/csrbin.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <istream>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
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

constexpr std::uint32_t swapped_byte_order_mark = 0x04030201;
constexpr std::uint32_t flag_has_values = 1U;
constexpr std::uint32_t flag_symmetric = 2U;
constexpr std::int64_t max_rows = 2147483647;  // 2^31 - 1
constexpr std::size_t header_size = 64;

// Byte offsets of the header fields.
constexpr std::size_t at_version = 8;
constexpr std::size_t at_byte_order = 12;
constexpr std::size_t at_index_size = 16;
constexpr std::size_t at_offset_size = 17;
constexpr std::size_t at_weight_size = 18;
constexpr std::size_t at_reserved_byte = 19;
constexpr std::size_t at_flags = 20;
constexpr std::size_t at_rows = 24;
constexpr std::size_t at_cols = 32;
constexpr std::size_t at_entries = 40;
constexpr std::size_t at_hash = 48;
constexpr std::size_t at_reserved = 56;

using HeaderBytes = std::array<unsigned char, header_size>;

template <class T>
T load(const HeaderBytes& bytes, std::size_t at) {
  T value{};
  std::memcpy(&value, bytes.data() + at, sizeof(T));
  return value;
}

template <class T>
void store(HeaderBytes& bytes, std::size_t at, T value) {
  std::memcpy(bytes.data() + at, &value, sizeof(T));
}

std::string hex32(std::uint32_t value) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result = "0x";
  for (int shift = 28; shift >= 0; shift -= 4) {
    result.push_back(digits[(value >> static_cast<unsigned>(shift)) & 0x0FU]);
  }
  return result;
}

struct Layout {
  std::int64_t rows = 0;
  std::int64_t entries = 0;
  bool has_values = false;
  bool symmetric = false;
  std::uint64_t hash = 0;
};

class HeaderCheck {
 public:
  HeaderCheck(const HeaderBytes& bytes, std::string_view source)
      : bytes_(&bytes), source_(source) {}

  [[nodiscard]] Layout run() const {
    check_identity();
    check_sizes();
    const auto flags = load<std::uint32_t>(*bytes_, at_flags);
    if ((flags & ~(flag_has_values | flag_symmetric)) != 0U) {
      fail(at_flags, "unknown flag bits " + hex32(flags & ~(flag_has_values | flag_symmetric)));
    }
    Layout layout;
    layout.has_values = (flags & flag_has_values) != 0U;
    layout.symmetric = (flags & flag_symmetric) != 0U;
    check_dimensions(layout);
    for (std::size_t k = at_reserved; k < header_size; ++k) {
      if ((*bytes_)[k] != 0) {
        fail(at_reserved, "reserved bytes are not zero");
      }
    }
    layout.hash = load<std::uint64_t>(*bytes_, at_hash);
    return layout;
  }

 private:
  [[noreturn]] void fail(std::size_t at, const std::string& reason) const {
    throw InputError(source_, PositionKind::byte, at, reason);
  }

  void check_identity() const {
    for (std::size_t k = 0; k < csrbin_magic.size(); ++k) {
      if ((*bytes_)[k] != csrbin_magic[k]) {
        fail(0, "not a .csrbin file (wrong magic number)");
      }
    }
    // A file of the other byte order also has a version in the other byte
    // order. Thus the byte-order mark is checked before the version.
    const auto mark = load<std::uint32_t>(*bytes_, at_byte_order);
    if (mark == swapped_byte_order_mark) {
      fail(at_byte_order,
           "the file has the other byte order; convert the Matrix Market file on this computer");
    }
    const auto version = load<std::uint32_t>(*bytes_, at_version);
    if (version != csrbin_version) {
      fail(at_version,
           "format version " + text::format_uint(version) + " is not supported (this reader: 1)");
    }
    if (mark != csrbin_byte_order_mark) {
      fail(at_byte_order, "broken byte-order mark " + hex32(mark));
    }
  }

  void check_size(std::size_t at, std::string_view name, std::size_t expected) const {
    const unsigned char size = (*bytes_)[at];
    if (size != expected) {
      fail(at, std::string(name) + " size " + text::format_uint(size) + " bytes; this build uses " +
                   text::format_uint(expected));
    }
  }

  void check_sizes() const {
    check_size(at_index_size, "index", sizeof(index_t));
    check_size(at_offset_size, "offset", sizeof(offset_t));
    check_size(at_weight_size, "weight", sizeof(weight_t));
    if ((*bytes_)[at_reserved_byte] != 0) {
      fail(at_reserved_byte, "reserved byte is not zero");
    }
  }

  void check_dimensions(Layout& layout) const {
    const auto rows = load<std::int64_t>(*bytes_, at_rows);
    if (rows < 0) {
      fail(at_rows, "rows " + text::format_int(rows) + " is negative");
    }
    if (rows > max_rows) {
      fail(at_rows, text::format_int(rows) + " rows; the limit is " + text::format_int(max_rows));
    }
    const auto cols = load<std::int64_t>(*bytes_, at_cols);
    if (cols != rows) {
      fail(at_cols, "a graph must be square: " + text::format_int(rows) + " rows, " +
                        text::format_int(cols) + " columns");
    }
    const auto entries = load<std::int64_t>(*bytes_, at_entries);
    if (entries < 0) {
      fail(at_entries, "entries " + text::format_int(entries) + " is negative");
    }
    if (entries > rows * (rows == 0 ? 0 : rows - 1)) {
      fail(at_entries, text::format_int(entries) + " entries are more than a graph with " +
                           text::format_int(rows) + " vertices can have");
    }
    layout.rows = rows;
    layout.entries = entries;
  }

  const HeaderBytes* bytes_;
  std::string_view source_;
};

// The expected file size, or no value on an overflow of 64 bits.
std::optional<std::uint64_t> expected_size(const Layout& layout) {
  const auto rows = static_cast<std::uint64_t>(layout.rows);
  const auto entries = static_cast<std::uint64_t>(layout.entries);
  const std::uint64_t per_entry = layout.has_values ? 12 : 4;
  constexpr std::uint64_t limit = ~std::uint64_t{0};
  if (entries > (limit - header_size - 8 * (rows + 1)) / per_entry) {
    return std::nullopt;
  }
  return header_size + 8 * (rows + 1) + per_entry * entries;
}

std::uint64_t file_size(std::istream& in, std::string_view source) {
  in.clear();
  in.seekg(0, std::ios_base::end);
  const std::streamoff size = in.tellg();
  if (size < 0) {
    throw IoError(source, "cannot determine the file size");
  }
  in.seekg(0, std::ios_base::beg);
  if (!in) {
    throw IoError(source, "cannot determine the file size");
  }
  return static_cast<std::uint64_t>(size);
}

template <class T>
void read_array(std::istream& in, std::string_view source, std::vector<T>& array) {
  const auto bytes = static_cast<std::streamsize>(array.size() * sizeof(T));
  in.read(reinterpret_cast<char*>(array.data()), bytes);
  if (in.gcount() != bytes) {
    throw IoError(source, "read failed");
  }
}

template <class T>
void write_array(std::ostream& out, std::span<const T> array) {
  out.write(reinterpret_cast<const char*>(array.data()),
            static_cast<std::streamsize>(array.size_bytes()));
}

// Checks the arrays (checks 16 to 18 of docs/architecture.md, 12.1).
void check_content(const Layout& layout, std::span<const offset_t> row_ptr,
                   std::span<const index_t> col_idx, std::span<const weight_t> values,
                   std::string_view source, ValueCheck check) {
  const auto rows = static_cast<std::uint64_t>(layout.rows);
  const std::uint64_t col_base = header_size + 8 * (rows + 1);
  const std::uint64_t value_base = col_base + 4 * col_idx.size();
  const auto defect = find_csr_defect(layout.rows, layout.rows, row_ptr, col_idx,
                                      static_cast<std::int64_t>(values.size()));
  if (defect.has_value()) {
    const auto k = static_cast<std::uint64_t>(defect->position);
    std::uint64_t at = 0;
    if (defect->array == CsrArray::row_ptr) {
      at = header_size + 8 * k;
    } else if (defect->array == CsrArray::col_idx) {
      at = col_base + 4 * k;
    } else if (defect->array == CsrArray::values) {
      at = value_base + 8 * k;
    }
    throw InputError(source, PositionKind::byte, at, defect->message);
  }
  for (std::size_t i = 0; i < rows; ++i) {
    for (auto k = static_cast<std::size_t>(row_ptr[i]);
         k < static_cast<std::size_t>(row_ptr[i + 1]); ++k) {
      if (static_cast<std::size_t>(col_idx[k]) == i) {
        throw InputError(source, PositionKind::byte, col_base + 4 * k,
                         "row " + text::format_uint(i) + " has the self-loop (" +
                             text::format_uint(i) + ", " + text::format_uint(i) + ")");
      }
    }
  }
  for (std::size_t k = 0; k < values.size(); ++k) {
    if (!std::isfinite(values[k])) {
      throw InputError(source, PositionKind::byte, value_base + 8 * k,
                       "value " + text::format_uint(k) + " is not a finite number");
    }
    if (check == ValueCheck::weight) {
      const std::string error = weight_error(values[k]);
      if (!error.empty()) {
        throw InputError(source, PositionKind::byte, value_base + 8 * k, error);
      }
    }
  }
}

}  // namespace

CsrbinContent read_csrbin(std::istream& in, std::string_view source, ValueCheck check) {
  const std::uint64_t size = file_size(in, source);
  if (size < header_size) {
    throw InputError(source,
                     "the file has " + text::format_uint(size) + " bytes; the header needs 64");
  }
  HeaderBytes bytes{};
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (in.gcount() != static_cast<std::streamsize>(bytes.size())) {
    throw IoError(source, "read failed");
  }
  const Layout layout = HeaderCheck(bytes, source).run();
  const auto expected = expected_size(layout);
  if (!expected.has_value() || *expected != size) {
    const std::string given =
        expected.has_value() ? text::format_uint(*expected) : "more than 18446744073709551615";
    throw InputError(source, "the header gives " + given + " bytes; the file has " +
                                 text::format_uint(size) + " bytes");
  }
  const auto rows = static_cast<std::size_t>(layout.rows);
  const auto entries = static_cast<std::size_t>(layout.entries);
  std::vector<offset_t> row_ptr(rows + 1);
  std::vector<index_t> col_idx(entries);
  std::vector<weight_t> values(layout.has_values ? entries : 0);
  read_array(in, source, row_ptr);
  read_array(in, source, col_idx);
  read_array(in, source, values);
  check_content(layout, row_ptr, col_idx, values, source, check);

  CsrbinContent content;
  content.form.structure =
      CsrMatrix<pattern_t>(static_cast<index_t>(layout.rows), static_cast<index_t>(layout.rows),
                           std::move(row_ptr), std::move(col_idx));
  content.form.values = std::move(values);
  content.hash = graph_hash(content.form.structure, content.form.values);
  if (content.hash != layout.hash) {
    throw InputError(source, PositionKind::byte, at_hash,
                     "the graph hash in the header differs from the content; the file is damaged");
  }
  content.symmetric = is_symmetric(content.form.structure, content.form.values);
  if (content.symmetric != layout.symmetric) {
    throw InputError(source, PositionKind::byte, at_flags,
                     layout.symmetric
                         ? "the flag 'symmetric' is set, but the matrix is not symmetric"
                         : "the flag 'symmetric' is not set, but the matrix is symmetric");
  }
  return content;
}

void write_csrbin(std::ostream& out, const NormalForm& form, std::string_view target) {
  const CsrMatrix<pattern_t>& s = form.structure;
  if (s.rows() != s.cols()) {
    throw std::invalid_argument("write_csrbin: the matrix is not square");
  }
  if (!form.values.empty() && form.values.size() != static_cast<std::size_t>(s.entries())) {
    throw std::invalid_argument("write_csrbin: the value count is not 0 and not the entry count");
  }
  for (index_t i = 0; i < s.rows(); ++i) {
    const auto row = static_cast<std::size_t>(i);
    for (auto k = static_cast<std::size_t>(s.row_ptr()[row]);
         k < static_cast<std::size_t>(s.row_ptr()[row + 1]); ++k) {
      if (s.col_idx()[k] == i) {
        throw std::invalid_argument("write_csrbin: row " + text::format_int(i) +
                                    " has a diagonal entry");
      }
    }
  }
  for (const weight_t value : form.values) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("write_csrbin: a value is not finite");
    }
  }
  const bool has_values = !form.values.empty();
  std::uint32_t flags = has_values ? flag_has_values : 0U;
  if (is_symmetric(s, form.values)) {
    flags |= flag_symmetric;
  }
  HeaderBytes bytes{};
  std::memcpy(bytes.data(), csrbin_magic.data(), csrbin_magic.size());
  store<std::uint32_t>(bytes, at_version, csrbin_version);
  store<std::uint32_t>(bytes, at_byte_order, csrbin_byte_order_mark);
  bytes[at_index_size] = sizeof(index_t);
  bytes[at_offset_size] = sizeof(offset_t);
  bytes[at_weight_size] = sizeof(weight_t);
  store<std::uint32_t>(bytes, at_flags, flags);
  store<std::int64_t>(bytes, at_rows, s.rows());
  store<std::int64_t>(bytes, at_cols, s.cols());
  store<std::int64_t>(bytes, at_entries, s.entries());
  store<std::uint64_t>(bytes, at_hash, graph_hash(s, form.values));
  write_array<unsigned char>(out, bytes);
  write_array<offset_t>(out, s.row_ptr());
  write_array<index_t>(out, s.col_idx());
  write_array<weight_t>(out, form.values);
  out.flush();
  if (!out) {
    throw IoError(target, "cannot write the file");
  }
}

}  // namespace sagmal
