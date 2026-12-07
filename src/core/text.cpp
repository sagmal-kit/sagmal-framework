#include "sagmal/core/internal/text.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <ios>
#include <istream>
#include <locale>
#include <optional>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"

namespace sagmal::text {

namespace {

constexpr std::size_t max_real_length = 128;
constexpr int real_digits = 17;

bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

bool is_blank(char c) noexcept { return c == ' ' || c == '\t'; }

// The number of digits at s[pos..].
std::size_t count_digits(std::string_view s, std::size_t pos) noexcept {
  std::size_t n = 0;
  while (pos + n < s.size() && is_digit(s[pos + n])) {
    ++n;
  }
  return n;
}

// The decimal grammar of parse_real. `nonzero` gets true if a digit of the
// mantissa is not 0.
bool real_grammar(std::string_view s, bool& nonzero) noexcept {
  std::size_t pos = 0;
  if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
    ++pos;
  }
  const std::size_t integer_digits = count_digits(s, pos);
  for (std::size_t i = pos; i < pos + integer_digits; ++i) {
    nonzero = nonzero || s[i] != '0';
  }
  pos += integer_digits;
  std::size_t fraction_digits = 0;
  if (pos < s.size() && s[pos] == '.') {
    ++pos;
    fraction_digits = count_digits(s, pos);
    for (std::size_t i = pos; i < pos + fraction_digits; ++i) {
      nonzero = nonzero || s[i] != '0';
    }
    pos += fraction_digits;
  }
  if (integer_digits == 0 && fraction_digits == 0) {
    return false;
  }
  if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
    ++pos;
    if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
      ++pos;
    }
    const std::size_t exponent_digits = count_digits(s, pos);
    if (exponent_digits == 0) {
      return false;
    }
    pos += exponent_digits;
  }
  return pos == s.size();
}

template <class T>
Parsed<T> parse_integer(std::string_view token) noexcept {
  Parsed<T> result;
  const char* const first = token.data();
  const char* const last = token.data() + token.size();
  const auto [ptr, ec] = std::from_chars(first, last, result.value);
  if (ec == std::errc::result_out_of_range) {
    result.status = ParseStatus::range;
  } else if (ec == std::errc{} && ptr == last) {
    result.status = ParseStatus::ok;
  } else {
    result.status = ParseStatus::syntax;
  }
  return result;
}

// The number of bytes of a valid UTF-8 sequence at s[pos..], or 0 for an
// invalid sequence. For an invalid sequence, `skip` gets the length of its
// maximal valid prefix (at least 1).
std::size_t utf8_sequence(std::string_view s, std::size_t pos, std::size_t& skip) noexcept {
  const auto lead = static_cast<unsigned char>(s[pos]);
  skip = 1;
  if (lead < 0x80U) {
    return 1;
  }
  std::size_t length = 0;
  unsigned char low = 0x80U;
  unsigned char high = 0xBFU;
  if (lead >= 0xC2U && lead <= 0xDFU) {
    length = 2;
  } else if (lead >= 0xE0U && lead <= 0xEFU) {
    length = 3;
    if (lead == 0xE0U) {
      low = 0xA0U;
    } else if (lead == 0xEDU) {
      high = 0x9FU;
    }
  } else if (lead >= 0xF0U && lead <= 0xF4U) {
    length = 4;
    if (lead == 0xF0U) {
      low = 0x90U;
    } else if (lead == 0xF4U) {
      high = 0x8FU;
    }
  } else {
    return 0;
  }
  for (std::size_t k = 1; k < length; ++k) {
    if (pos + k >= s.size()) {
      skip = k;
      return 0;
    }
    const auto byte = static_cast<unsigned char>(s[pos + k]);
    const unsigned char min = k == 1 ? low : 0x80U;
    const unsigned char max = k == 1 ? high : 0xBFU;
    if (byte < min || byte > max) {
      skip = k;
      return 0;
    }
  }
  return length;
}

}  // namespace

Parsed<std::int64_t> parse_int64(std::string_view token) noexcept {
  if (!token.empty() && token.front() == '+') {
    token.remove_prefix(1);
    if (token.empty() || !is_digit(token.front())) {
      return {};
    }
  }
  return parse_integer<std::int64_t>(token);
}

Parsed<std::uint64_t> parse_uint64(std::string_view token) noexcept {
  return parse_integer<std::uint64_t>(token);
}

Parsed<std::uint64_t> parse_hex16(std::string_view token) noexcept {
  constexpr std::size_t digits = 16;
  Parsed<std::uint64_t> result;
  if (token.size() != digits) {
    return result;
  }
  std::uint64_t value = 0;
  for (const char c : token) {
    std::uint64_t digit = 0;
    if (is_digit(c)) {
      digit = static_cast<std::uint64_t>(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      digit = static_cast<std::uint64_t>(c - 'a') + 10U;
    } else {
      return result;
    }
    value = (value << 4U) | digit;
  }
  result.value = value;
  result.status = ParseStatus::ok;
  return result;
}

Parsed<double> parse_real(std::string_view token) {
  Parsed<double> result;
  bool nonzero = false;
  if (token.size() > max_real_length || !real_grammar(token, nonzero)) {
    return result;
  }
  // libstdc++ 10 has no std::from_chars for double. A stream with the
  // classic locale gives the same result with each compiler; the global
  // locale has no effect (docs/architecture.md, 12.4).
  thread_local std::istringstream in = [] {
    std::istringstream stream;
    stream.imbue(std::locale::classic());
    return stream;
  }();
  in.clear();
  in.str(std::string(token));
  double value = 0.0;
  in >> value;
  if (in.fail()) {
    // libstdc++ sets failbit for an overflow to +-HUGE_VAL. The grammar
    // check above excludes the other reasons.
    result.status = ParseStatus::range;
    return result;
  }
  if (!in.eof()) {
    return result;
  }
  if (value == 0.0 && nonzero) {
    result.status = ParseStatus::range;  // underflow to zero
    return result;
  }
  result.value = value;
  result.status = ParseStatus::ok;
  return result;
}

std::string format_real(double value) {
  if (std::isnan(value)) {
    return "nan";
  }
  if (std::isinf(value)) {
    return value > 0.0 ? "inf" : "-inf";
  }
  thread_local std::ostringstream out = [] {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(real_digits);
    return stream;
  }();
  out.str(std::string());
  out.clear();
  out << value;
  return out.str();
}

std::string format_real_shortest(double value) {
  if (!std::isfinite(value)) {
    return format_real(value);
  }
  if (value == 0.0) {
    return std::signbit(value) ? "-0" : "0";
  }
  std::string best;
  // Each double from 2^53 on is an integer; below 2^63 the integer text is
  // exact.
  if (std::fabs(value) < std::ldexp(1.0, 63) && std::nearbyint(value) == value) {
    best = format_int(static_cast<std::int64_t>(value));
  }
  thread_local std::ostringstream out = [] {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    return stream;
  }();
  for (int digits = 1; digits <= real_digits; ++digits) {
    out.str(std::string());
    out.clear();
    out << std::setprecision(digits) << value;
    std::string candidate = out.str();
    const auto parsed = parse_real(candidate);
    if (parsed.ok() && parsed.value == value) {
      if (best.empty() || candidate.size() < best.size()) {
        best = std::move(candidate);
      }
      break;
    }
  }
  return best;
}

std::string format_int(std::int64_t value) {
  std::array<char, 24> buffer{};
  const auto [ptr, ec] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  static_cast<void>(ec);  // the buffer is large enough for each int64
  return {buffer.data(), ptr};
}

std::string format_uint(std::uint64_t value) {
  std::array<char, 24> buffer{};
  const auto [ptr, ec] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  static_cast<void>(ec);  // the buffer is large enough for each uint64
  return {buffer.data(), ptr};
}

std::string format_hex16(std::uint64_t value) {
  constexpr std::string_view hex_digits = "0123456789abcdef";
  std::string text(16, '0');
  for (std::size_t i = text.size(); i > 0; --i) {
    text[i - 1] = hex_digits[static_cast<std::size_t>(value & 0xFU)];
    value >>= 4U;
  }
  return text;
}

std::vector<std::string_view> split_fields(std::string_view line) {
  std::vector<std::string_view> fields;
  std::size_t pos = 0;
  while (pos < line.size()) {
    while (pos < line.size() && is_blank(line[pos])) {
      ++pos;
    }
    const std::size_t start = pos;
    while (pos < line.size() && !is_blank(line[pos])) {
      ++pos;
    }
    if (pos > start) {
      fields.push_back(line.substr(start, pos - start));
    }
  }
  return fields;
}

std::optional<unsigned char> first_control_byte(std::string_view line) noexcept {
  for (const char c : line) {
    const auto byte = static_cast<unsigned char>(c);
    if ((byte < 0x20U && byte != '\t') || byte == 0x7FU) {
      return byte;
    }
  }
  return std::nullopt;
}

std::string ascii_only(std::string_view text) {
  std::string result(text);
  for (char& c : result) {
    const auto byte = static_cast<unsigned char>(c);
    if (byte < 0x20U || byte > 0x7EU) {
      c = '?';
    }
  }
  return result;
}

std::string quoted(std::string_view text) { return "'" + ascii_only(text) + "'"; }

std::string byte_text(unsigned char byte) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result = "0x";
  result.push_back(digits[byte >> 4U]);
  result.push_back(digits[byte & 0x0FU]);
  return result;
}

std::string valid_utf8(std::string_view text) {
  std::string result;
  result.reserve(text.size());
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t skip = 1;
    const std::size_t length = utf8_sequence(text, pos, skip);
    if (length == 0) {
      result += '?';
      pos += skip;
    } else {
      result.append(text.substr(pos, length));
      pos += length;
    }
  }
  return result;
}

LineReader::LineReader(std::istream& in, std::string source, std::size_t max_bytes)
    : in_(&in), source_(std::move(source)), max_bytes_(max_bytes) {}

bool LineReader::next() {
  std::streambuf* const buffer = in_->rdbuf();
  if (buffer == nullptr || in_->bad()) {
    throw IoError(source_, "read failed");
  }
  line_.clear();
  const std::uint64_t line_number = number_ + 1;
  bool any = false;
  bool too_long = false;
  try {
    for (auto c = buffer->sbumpc(); c != std::char_traits<char>::eof(); c = buffer->sbumpc()) {
      any = true;
      if (c == '\n') {
        break;
      }
      if (line_.size() > max_bytes_) {
        too_long = true;  // more than max_bytes + 1 bytes: no CR can save the line
        break;
      }
      line_.push_back(std::char_traits<char>::to_char_type(c));
    }
  } catch (const std::exception&) {
    // A stream buffer reports a read error with an exception.
    in_->setstate(std::ios_base::badbit);
    throw IoError(source_, "read failed");
  }
  if (!any) {
    return false;
  }
  number_ = line_number;
  if (!line_.empty() && line_.back() == '\r') {
    line_.pop_back();
  }
  if (too_long || line_.size() > max_bytes_) {
    throw InputError(source_, PositionKind::line, number_,
                     "the line is longer than " + std::to_string(max_bytes_) + " bytes");
  }
  return true;
}

std::string_view LineReader::line() const noexcept { return line_; }

std::uint64_t LineReader::number() const noexcept { return number_; }

FieldLineReader::FieldLineReader(std::istream& in, std::string source, std::size_t max_bytes)
    : reader_(in, source, max_bytes), source_(std::move(source)) {}

bool FieldLineReader::next() {
  if (!reader_.next()) {
    return false;
  }
  const auto control = first_control_byte(reader_.line());
  if (control.has_value()) {
    fail("unexpected byte " + byte_text(*control));
  }
  fields_ = split_fields(reader_.line());
  return true;
}

std::string_view FieldLineReader::line() const noexcept { return reader_.line(); }

const std::vector<std::string_view>& FieldLineReader::fields() const noexcept { return fields_; }

std::uint64_t FieldLineReader::number() const noexcept { return reader_.number(); }

const std::string& FieldLineReader::source() const noexcept { return source_; }

void FieldLineReader::fail(const std::string& reason) const {
  throw InputError(source_, PositionKind::line, reader_.number(), reason);
}

}  // namespace sagmal::text
