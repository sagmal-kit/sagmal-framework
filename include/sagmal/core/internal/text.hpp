// Text helpers of the core: numbers, fields, control bytes and lines. The
// number text does not depend on the locale.

#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sagmal::text {

enum class ParseStatus : std::uint8_t { ok, syntax, range };

// The result of a parse. The value is valid only when ok() is true.
template <class T>
struct Parsed {
  T value{};
  ParseStatus status = ParseStatus::syntax;
  [[nodiscard]] bool ok() const noexcept { return status == ParseStatus::ok; }
};

// [+-]?[0-9]+
[[nodiscard]] Parsed<std::int64_t> parse_int64(std::string_view token) noexcept;
// [0-9]+
[[nodiscard]] Parsed<std::uint64_t> parse_uint64(std::string_view token) noexcept;
// Exactly 16 of [0-9a-f].
[[nodiscard]] Parsed<std::uint64_t> parse_hex16(std::string_view token) noexcept;
// [+-]? ( D+ ('.' D*)? | '.' D+ ) ( [eE] [+-]? D+ )?, at most 128 characters.
// Overflow and underflow to zero give ParseStatus::range.
[[nodiscard]] Parsed<double> parse_real(std::string_view token);
// 17 significant digits as "%.17g"; "nan", "inf" and "-inf" for the values
// that are not finite.
[[nodiscard]] std::string format_real(double value);
// The shortest text of the grammar of parse_real that reads back to the
// same value: the integer text for an integer below 2^63, else the fewest
// significant digits as "%.<p>g". "-0" for -0.0; "nan", "inf" and "-inf" as
// format_real (docs/architecture.md, 13.21: the vector files).
[[nodiscard]] std::string format_real_shortest(double value);
[[nodiscard]] std::string format_int(std::int64_t value);
[[nodiscard]] std::string format_uint(std::uint64_t value);
// 16 lower-case hex digits.
[[nodiscard]] std::string format_hex16(std::uint64_t value);

// Fields are separated by runs of SP and TAB. Leading and trailing blanks
// are ignored.
[[nodiscard]] std::vector<std::string_view> split_fields(std::string_view line);
// The first byte below 0x20 other than TAB, or 0x7F. No value: the line has
// none.
[[nodiscard]] std::optional<unsigned char> first_control_byte(std::string_view line) noexcept;
// Each byte outside 0x20..0x7E becomes '?'.
[[nodiscard]] std::string ascii_only(std::string_view text);

// "'<text>'" with ascii_only: a name in a message.
[[nodiscard]] std::string quoted(std::string_view text);

// "0x1f": a byte in a message of a reader.
[[nodiscard]] std::string byte_text(unsigned char byte);
// Each invalid UTF-8 sequence becomes '?'.
[[nodiscard]] std::string valid_utf8(std::string_view text);

// Reads physical lines with a length limit.
class LineReader {
 public:
  LineReader(std::istream& in, std::string source, std::size_t max_bytes = 65536);

  // Reads the next physical line. Returns false at the end of the input.
  // Removes the LF and one CR directly before it or before the end. Keeps at
  // most max_bytes + 1 bytes of one line in memory. Throws
  // InputError(source, line, "the line is longer than <max_bytes> bytes")
  // and IoError(source, "read failed").
  [[nodiscard]] bool next();
  [[nodiscard]] std::string_view line() const noexcept;
  // The number of the current line, from 1. Empty lines count.
  [[nodiscard]] std::uint64_t number() const noexcept;

 private:
  std::istream* in_;
  std::string source_;
  std::size_t max_bytes_;
  std::string line_;
  std::uint64_t number_ = 0;
};

// Reads the lines of a text format (11.6, 12.2, 13.21): each line must not
// hold a control byte, and its fields are split at spaces and tabs.
class FieldLineReader {
 public:
  FieldLineReader(std::istream& in, std::string source, std::size_t max_bytes = 65536);

  // Reads the next line and splits it. Returns false at the end of the
  // input. Throws the errors of LineReader::next, and InputError(source,
  // line, "unexpected byte 0x..") for a control byte.
  [[nodiscard]] bool next();
  [[nodiscard]] std::string_view line() const noexcept;
  // The fields of the current line; valid until the next call of next().
  [[nodiscard]] const std::vector<std::string_view>& fields() const noexcept;
  // The number of the current line, from 1.
  [[nodiscard]] std::uint64_t number() const noexcept;
  [[nodiscard]] const std::string& source() const noexcept;
  // Throws InputError(source, the current line, reason).
  [[noreturn]] void fail(const std::string& reason) const;

 private:
  LineReader reader_;
  std::string source_;
  std::vector<std::string_view> fields_;
};

}  // namespace sagmal::text
