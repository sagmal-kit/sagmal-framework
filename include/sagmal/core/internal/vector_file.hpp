// The vector file, format version 1 (docs/architecture.md, 13.21). It holds
// x, a mask, an expected result or a full result (13.23). The values are the
// value words of 13.19, so the reader and the writer need no semiring type.

#pragma once

#include <cstdint>
#include <istream>
#include <optional>
#include <ostream>
#include <span>
#include <string_view>
#include <vector>

#include "sagmal/core/types.hpp"

namespace sagmal {

inline constexpr int vector_file_version = 1;

// The kinds of 13.21. The value words of each kind (13.19):
//   real     one word: the canonical bits of the double (+0.0 and -0.0 give 0)
//   integer  one word: the int64 value in two's complement
//   int_int  two words: two int64 values
//   real_int two words: a real, then an int64 value
//   mask     one word: the value 0 .. 255
enum class VectorKind : std::uint8_t { real, integer, int_int, real_int, mask };

// "real", "int", "int-int", "real-int" or "mask".
[[nodiscard]] std::string_view vector_kind_name(VectorKind kind) noexcept;
// The inverse of vector_kind_name. No value for another text.
[[nodiscard]] std::optional<VectorKind> vector_kind_from_name(std::string_view text) noexcept;
// 1 or 2.
[[nodiscard]] int vector_kind_words(VectorKind kind) noexcept;

// The values to write. No copy.
struct VectorView {
  VectorKind kind = VectorKind::real;
  std::span<const std::uint64_t> words;  // vector_kind_words(kind) words for each entry
  std::span<const std::uint8_t> kept;    // empty, or one flag for each entry: not 0 writes '.'
};

// A vector file in memory.
struct VectorFile {
  VectorKind kind = VectorKind::real;
  index_t length = 0;
  std::vector<std::uint64_t> words;  // vector_kind_words(kind) words for each entry; 0 for '.'
  std::vector<std::uint8_t> kept;    // one flag for each entry: 1 for '.' ("keeps the sentinel")
  [[nodiscard]] VectorView view() const noexcept;
};

// Whether the value '.' is valid: allow for an expected file and a full
// result, refuse for an x file and a mask file.
enum class KeptValues : std::uint8_t { refuse, allow };

// Reads a vector file with the line rules of 12.2. Line k + 2 holds the
// index k, for each k from 0 to length-1. Throws InputError(source, line,
// reason) and IoError(source, "read failed").
[[nodiscard]] VectorFile read_vector_file(std::istream& in, std::string_view source,
                                          KeptValues kept);

// Writes the header line and one line for each entry, each with LF. A real
// gets the shortest text of 12.4 that reads back to the same value, and 0
// for -0.0. std::invalid_argument: the word count is not a multiple of the
// kind, the kept flags do not fit, more than 2^31 - 1 entries, or a mask
// value above 255. IoError(target, "cannot write the file") on a stream
// failure.
void write_vector_file(std::ostream& out, const VectorView& values, std::string_view target);

// An upper limit of the bytes that write_vector_file writes for `length`
// entries of the kind (13.23: the space check before a write).
[[nodiscard]] std::uint64_t vector_file_size_limit(VectorKind kind, index_t length) noexcept;

// The matrix file, format version 1 (architecture 13.21, 15.6.2): a mask, an
// expected result or a full result of K2. Line 1 is "sagmal-matrix 1 <kind>
// <rows> <cols>"; then one line "<row> <col> <value>" for each entry, or
// "<row> <col>" for the kind pattern. Indices start at 0. The lines go by
// row, then by column, and each position comes once. The line rules and the
// value texts are those of the vector file.
inline constexpr int matrix_file_version = 1;

// The values to write. No copy. The writer writes the pairs that it gets,
// also wrong ones (a column outside the size, a column two times), so that
// the full result of a wrong kernel shows them (15.6.5).
struct MatrixView {
  std::optional<VectorKind> kind;  // real or integer; no value: pattern (no values)
  index_t rows = 0;
  index_t cols = 0;
  std::span<const offset_t> row_ptr;     // rows + 1 entries, from 0, not decreasing
  std::span<const index_t> col_idx;      // row_ptr[rows] entries
  std::span<const std::uint64_t> words;  // one word for each entry; empty for pattern
  std::span<const std::uint8_t> kept;    // empty, or one flag for each entry: not 0 writes '.'
};

// A matrix file in memory.
struct MatrixFile {
  std::optional<VectorKind> kind;  // real or integer; no value: pattern
  index_t rows = 0;
  index_t cols = 0;
  std::vector<offset_t> row_ptr;     // rows + 1 entries
  std::vector<index_t> col_idx;      // the columns of each row, ascending
  std::vector<std::uint64_t> words;  // one word for each entry, 0 for '.'; empty for pattern
  std::vector<std::uint8_t> kept;    // one flag for each entry (1 for '.'); empty for pattern
  [[nodiscard]] MatrixView view() const noexcept;
};

// "real", "int" or "pattern".
[[nodiscard]] std::string_view matrix_kind_name(std::optional<VectorKind> kind) noexcept;

// Reads a matrix file with the line rules of 12.2. Throws InputError(source,
// line, reason) for a broken file: a pair outside the size, a pair that is
// not after the pair before it, a value in a pattern file, a missing value,
// or a '.' where `kept` refuses it. IoError(source, "read failed").
[[nodiscard]] MatrixFile read_matrix_file(std::istream& in, std::string_view source,
                                          KeptValues kept);

// Writes the header line and one line for each entry, each with LF. A real
// gets the shortest text of 12.4, and 0 for -0.0. std::invalid_argument: a
// kind other than real, integer or pattern, rows or cols below 0, row_ptr
// that does not fit rows or col_idx, words or kept flags that do not fit the
// entries, or words in a pattern view. IoError(target, "cannot write the
// file") on a stream failure.
void write_matrix_file(std::ostream& out, const MatrixView& matrix, std::string_view target);

// The exact number of bytes that write_matrix_file writes (15.6.5: the space
// check before the write of a K2 result). std::invalid_argument as
// write_matrix_file.
[[nodiscard]] std::uint64_t matrix_file_size(const MatrixView& matrix);

}  // namespace sagmal
