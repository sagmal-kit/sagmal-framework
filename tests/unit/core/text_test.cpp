// Tests of the text helpers: numbers, fields, control bytes, UTF-8 and
// LineReader (docs/architecture.md, 12.4 and 12.5).

#include "sagmal/core/internal/text.hpp"

#include <gtest/gtest.h>

#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/random.hpp"
#include "support/failing_streambuf.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

using text::ParseStatus;

std::uint64_t bits_of(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

double double_of(std::uint64_t bits) {
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

TEST(ParseInt64, AcceptsTable) {
  const std::vector<std::pair<std::string, std::int64_t>> table{
      {"0", 0},
      {"-9223372036854775808", std::numeric_limits<std::int64_t>::min()},
      {"9223372036854775807", std::numeric_limits<std::int64_t>::max()},
      {"+5", 5},
      {"-12", -12},
      {"007", 7},
      {"+0012", 12}};
  for (const auto& [token, value] : table) {
    const auto parsed = text::parse_int64(token);
    EXPECT_TRUE(parsed.ok()) << token;
    EXPECT_EQ(parsed.value, value) << token;
  }
}

TEST(ParseInt64, RefusesTable) {
  for (const std::string token : {"", "+", "-", "1a", "1 ", " 1", "+-1", "--1", "1.0", "0x10"}) {
    EXPECT_EQ(text::parse_int64(token).status, ParseStatus::syntax) << "'" << token << "'";
  }
  EXPECT_EQ(text::parse_int64("9223372036854775808").status, ParseStatus::range);
  EXPECT_EQ(text::parse_int64("-9223372036854775809").status, ParseStatus::range);
}

TEST(ParseUint64, AcceptsMaxRefusesSign) {
  const auto max = text::parse_uint64("18446744073709551615");
  EXPECT_TRUE(max.ok());
  EXPECT_EQ(max.value, std::numeric_limits<std::uint64_t>::max());
  EXPECT_EQ(text::parse_uint64("18446744073709551616").status, ParseStatus::range);
  EXPECT_EQ(text::parse_uint64("-1").status, ParseStatus::syntax);
  EXPECT_EQ(text::parse_uint64("+1").status, ParseStatus::syntax);
  EXPECT_EQ(text::parse_uint64("").status, ParseStatus::syntax);
  EXPECT_EQ(text::parse_uint64("12x").status, ParseStatus::syntax);
}

TEST(ParseHex16, ExactlySixteenLowerDigits) {
  const auto ok = text::parse_hex16("0123456789abcdef");
  EXPECT_TRUE(ok.ok());
  EXPECT_EQ(ok.value, 0x0123456789abcdefULL);
  EXPECT_EQ(text::parse_hex16("ffffffffffffffff").value, std::numeric_limits<std::uint64_t>::max());
  for (const std::string token :
       {"0123456789abcde", "0123456789abcdef0", "0123456789ABCDEF", "0123456789abcdeg", ""}) {
    EXPECT_FALSE(text::parse_hex16(token).ok()) << token;
  }
}

TEST(ParseReal, AcceptsGrammar) {
  const std::vector<std::pair<std::string, double>> table{
      {"1", 1.0},
      {"-1.5", -1.5},
      {"+2.5e-3", 2.5e-3},
      {".5", 0.5},
      {"5.", 5.0},
      {"1E+3", 1000.0},
      {"-0", -0.0},
      {"2.2250738585072014e-308", 2.2250738585072014e-308},
      {"4.9406564584124654e-324", 4.9406564584124654e-324},
      {"1.7976931348623157e308", 1.7976931348623157e308},
      {"0.0e5", 0.0}};
  for (const auto& [token, value] : table) {
    const auto parsed = text::parse_real(token);
    EXPECT_TRUE(parsed.ok()) << token;
    EXPECT_EQ(bits_of(parsed.value), bits_of(value)) << token;
  }
}

TEST(ParseReal, RefusesSyntax) {
  for (const std::string token : {"", "abc", "nan", "inf", "-inf", "0x1p3", "1,5", "1e", "--1",
                                  "1.5.2", ".", "e5", " 1", "1 ", "+", "1e+", "1d5"}) {
    EXPECT_EQ(text::parse_real(token).status, ParseStatus::syntax) << "'" << token << "'";
  }
  const std::string long_token(129, '1');
  EXPECT_EQ(text::parse_real(long_token).status, ParseStatus::syntax);
  EXPECT_TRUE(text::parse_real(std::string(128, '1')).ok());
}

TEST(ParseReal, RefusesRange) {
  for (const std::string token : {"1e400", "-1e400", "1e-400", "-1e-400"}) {
    EXPECT_EQ(text::parse_real(token).status, ParseStatus::range) << token;
  }
}

TEST(FormatReal, GoldenTable) {
  EXPECT_EQ(text::format_real(0.1), "0.10000000000000001");
  EXPECT_EQ(text::format_real(1.0), "1");
  EXPECT_EQ(text::format_real(1e21), "1e+21");
  EXPECT_EQ(text::format_real(1e-7), "9.9999999999999995e-08");
  EXPECT_EQ(text::format_real(-0.0), "-0");
}

TEST(FormatReal, NonFinite) {
  EXPECT_EQ(text::format_real(std::numeric_limits<double>::quiet_NaN()), "nan");
  EXPECT_EQ(text::format_real(-std::numeric_limits<double>::quiet_NaN()), "nan");
  EXPECT_EQ(text::format_real(std::numeric_limits<double>::infinity()), "inf");
  EXPECT_EQ(text::format_real(-std::numeric_limits<double>::infinity()), "-inf");
}

TEST(FormatInteger, DecimalAndHex) {
  EXPECT_EQ(text::format_int(std::numeric_limits<std::int64_t>::min()), "-9223372036854775808");
  EXPECT_EQ(text::format_int(0), "0");
  EXPECT_EQ(text::format_uint(std::numeric_limits<std::uint64_t>::max()), "18446744073709551615");
  EXPECT_EQ(text::format_hex16(0x1ffd722f18ffb733ULL), "1ffd722f18ffb733");
  EXPECT_EQ(text::format_hex16(0), "0000000000000000");
}

TEST(RealText, RoundTripRandomBits) {
  // 10^4 draws for each seed keep the test below 1 s in a debug build.
  constexpr int draws = 10000;
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (int i = 0; i < draws; ++i) {
      const double value = double_of(rng.next());
      if (!std::isfinite(value)) {
        continue;
      }
      const std::string written = text::format_real(value);
      const auto parsed = text::parse_real(written);
      ASSERT_TRUE(parsed.ok()) << written;
      ASSERT_EQ(bits_of(parsed.value), bits_of(value)) << written;
    }
  }
}

// A decimal point ',' as in a German locale.
class CommaPunct final : public std::numpunct<char> {
 protected:
  [[nodiscard]] char do_decimal_point() const override { return ','; }
  [[nodiscard]] char do_thousands_sep() const override { return '.'; }
  [[nodiscard]] std::string do_grouping() const override { return "\3"; }
};

void expect_tables() {
  EXPECT_EQ(text::format_real(0.1), "0.10000000000000001");
  EXPECT_EQ(text::format_real(1234567.5), "1234567.5");
  EXPECT_EQ(text::parse_real("1234567.5").value, 1234567.5);
  EXPECT_EQ(text::parse_real("-1.5").value, -1.5);
  EXPECT_EQ(text::parse_real("1,5").status, ParseStatus::syntax);
}

TEST(RealText, IgnoresGlobalCppLocale) {
  const std::locale previous =
      std::locale::global(std::locale(std::locale::classic(), new CommaPunct));
  expect_tables();
  std::locale::global(previous);
}

TEST(RealText, IgnoresCLocale) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): the test changes the C locale on purpose, on one thread.
  const char* const old = std::setlocale(LC_ALL, nullptr);
  const std::string previous = old == nullptr ? "C" : old;
  // NOLINTNEXTLINE(concurrency-mt-unsafe): see above.
  if (std::setlocale(LC_ALL, "de_DE.UTF-8") == nullptr) {
    GTEST_SKIP() << "the locale de_DE.UTF-8 is not installed";
  }
  expect_tables();
  // NOLINTNEXTLINE(concurrency-mt-unsafe): see above.
  static_cast<void>(std::setlocale(LC_ALL, previous.c_str()));
}

TEST(SplitFields, SpacesTabsEdges) {
  using Fields = std::vector<std::string_view>;
  EXPECT_EQ(text::split_fields(""), Fields{});
  EXPECT_EQ(text::split_fields(" \t "), Fields{});
  EXPECT_EQ(text::split_fields("a"), Fields{"a"});
  EXPECT_EQ(text::split_fields("  a \t\tb  c\t"), (Fields{"a", "b", "c"}));
  EXPECT_EQ(text::split_fields("1 2 3.5"), (Fields{"1", "2", "3.5"}));
}

TEST(FirstControlByte, TabAllowedOthersFound) {
  using namespace std::string_view_literals;
  EXPECT_FALSE(text::first_control_byte("a\tb c~"sv).has_value());
  EXPECT_FALSE(text::first_control_byte("\xc3\xa9"sv).has_value());
  EXPECT_EQ(text::first_control_byte("a\0b"sv), std::optional<unsigned char>(0x00));
  EXPECT_EQ(text::first_control_byte("a\ab\x1f"sv), std::optional<unsigned char>(0x07));
  EXPECT_EQ(text::first_control_byte("a\rb"sv), std::optional<unsigned char>(0x0D));
  EXPECT_EQ(text::first_control_byte("a\x7f"sv), std::optional<unsigned char>(0x7F));
}

TEST(AsciiOnly, ReplacesNonAscii) {
  using namespace std::string_view_literals;
  EXPECT_EQ(text::ascii_only("plain text ~"sv), "plain text ~");
  EXPECT_EQ(text::ascii_only("caf\xc3\xa9"sv), "caf??");
  EXPECT_EQ(text::ascii_only("a\tb\nc\x7f"sv), "a?b?c?");
}

TEST(ValidUtf8, KeepsValidReplacesInvalid) {
  using namespace std::string_view_literals;
  EXPECT_EQ(text::valid_utf8("caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80"sv),
            "caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80");
  EXPECT_EQ(text::valid_utf8("a\xff"
                             "b"sv),
            "a?b");
  EXPECT_EQ(text::valid_utf8("\xc3"sv), "?");            // cut sequence
  EXPECT_EQ(text::valid_utf8("\xc0\xaf"sv), "??");       // overlong form
  EXPECT_EQ(text::valid_utf8("\xed\xa0\x80"sv), "???");  // surrogate
  EXPECT_EQ(text::valid_utf8("\xe2\x82"
                             "x"sv),
            "?x");                                            // a cut sequence before an ASCII byte
  EXPECT_EQ(text::valid_utf8("\xf4\x90\x80\x80"sv), "????");  // above U+10FFFF
}

std::vector<std::string> all_lines(const std::string& input) {
  std::istringstream in(input);
  text::LineReader reader(in, "f.txt");
  std::vector<std::string> lines;
  while (reader.next()) {
    lines.emplace_back(reader.line());
    EXPECT_EQ(reader.number(), lines.size());
  }
  return lines;
}

TEST(LineReader, StripsOneCrCountsEmptyLines) {
  EXPECT_EQ(all_lines("a\r\n\nb\r\r\n\r\nc\n"),
            (std::vector<std::string>{"a", "", "b\r", "", "c"}));
}

TEST(LineReader, LastLineWithoutLf) {
  EXPECT_EQ(all_lines("a\nb"), (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(all_lines("a\nb\r"), (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(all_lines("\n"), (std::vector<std::string>{""}));
}

TEST(LineReader, EmptyStream) {
  EXPECT_TRUE(all_lines("").empty());
  std::istringstream in("");
  text::LineReader reader(in, "f.txt");
  EXPECT_FALSE(reader.next());
  EXPECT_FALSE(reader.next());
  EXPECT_EQ(reader.number(), 0U);
}

TEST(LineReader, LimitExactAndPlusOne) {
  const std::string exact(65536, 'x');
  EXPECT_EQ(all_lines("a\n" + exact + "\r\nb"), (std::vector<std::string>{"a", exact, "b"}));
  std::istringstream in("a\n" + exact + "y\nb\n");
  text::LineReader reader(in, "f.txt");
  ASSERT_TRUE(reader.next());
  try {
    static_cast<void>(reader.next());
    FAIL() << "a line with 65537 bytes was accepted";
  } catch (const InputError& error) {
    EXPECT_EQ(error.kind(), PositionKind::line);
    EXPECT_EQ(error.position(), 2U);
    EXPECT_STREQ(error.what(), "f.txt:2: the line is longer than 65536 bytes");
  }
}

TEST(LineReader, StreamFailureIsIoError) {
  testing::FailingStreambuf buffer("a\nbc\n", 3);
  std::istream in(&buffer);
  text::LineReader reader(in, "g.mtx");
  ASSERT_TRUE(reader.next());
  EXPECT_EQ(reader.line(), "a");
  try {
    static_cast<void>(reader.next());
    FAIL() << "the read failure was not reported";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "g.mtx: read failed");
  }
}

TEST(FormatRealShortest, GoldenTable) {
  EXPECT_EQ(text::format_real_shortest(0.5), "0.5");
  EXPECT_EQ(text::format_real_shortest(0.1), "0.1");
  EXPECT_EQ(text::format_real_shortest(687.0), "687");
  EXPECT_EQ(text::format_real_shortest(-17.0), "-17");
  EXPECT_EQ(text::format_real_shortest(1024000.0), "1024000");
  EXPECT_EQ(text::format_real_shortest(-2.5), "-2.5");
  EXPECT_EQ(text::format_real_shortest(1e21), "1e+21");
  EXPECT_EQ(text::format_real_shortest(1e-7), "1e-07");
  EXPECT_EQ(text::format_real_shortest(2048.5), "2048.5");
  EXPECT_EQ(text::format_real_shortest(-1.7976931348623157e308), "-1.7976931348623157e+308");
  EXPECT_EQ(text::format_real_shortest(0.0), "0");
  EXPECT_EQ(text::format_real_shortest(-0.0), "-0");
  EXPECT_EQ(text::format_real_shortest(std::numeric_limits<double>::quiet_NaN()), "nan");
  EXPECT_EQ(text::format_real_shortest(-std::numeric_limits<double>::infinity()), "-inf");
}

TEST(FormatRealShortest, RoundTripRandomBits) {
  // Up to 17 trials for each value: 2000 draws for each seed keep the test
  // below 1 s in a debug build.
  constexpr int draws = 2000;
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (int i = 0; i < draws; ++i) {
      const double value = double_of(rng.next());
      if (!std::isfinite(value)) {
        continue;
      }
      const std::string written = text::format_real_shortest(value);
      const auto parsed = text::parse_real(written);
      ASSERT_TRUE(parsed.ok()) << written;
      ASSERT_EQ(bits_of(parsed.value), bits_of(value)) << written;
      ASSERT_LE(written.size(), text::format_real(value).size()) << written;
    }
  }
}

TEST(Quoted, MakesTheTextAscii) {
  EXPECT_EQ(text::quoted("main"), "'main'");
  EXPECT_EQ(text::quoted(""), "''");
  EXPECT_EQ(text::quoted("a\xc3\xa4"), "'" + text::ascii_only("a\xc3\xa4") + "'");
}

TEST(ByteText, TwoHexDigits) {
  EXPECT_EQ(text::byte_text(0x00), "0x00");
  EXPECT_EQ(text::byte_text(0x1f), "0x1f");
  EXPECT_EQ(text::byte_text(0xff), "0xff");
}

TEST(FieldLineReader, SplitsEachLineAndCountsLines) {
  std::istringstream in("a b\tc\r\n\n  x  \n");
  text::FieldLineReader reader(in, "f.txt");
  ASSERT_TRUE(reader.next());
  EXPECT_EQ(reader.fields(), (std::vector<std::string_view>{"a", "b", "c"}));
  EXPECT_EQ(reader.number(), 1U);
  ASSERT_TRUE(reader.next());
  EXPECT_TRUE(reader.fields().empty());
  ASSERT_TRUE(reader.next());
  EXPECT_EQ(reader.fields(), (std::vector<std::string_view>{"x"}));
  EXPECT_EQ(reader.line(), "  x  ");
  EXPECT_EQ(reader.number(), 3U);
  EXPECT_FALSE(reader.next());
  EXPECT_EQ(reader.source(), "f.txt");
}

TEST(FieldLineReader, ControlByteIsAnInputErrorWithItsLine) {
  std::istringstream in(std::string("ok\nbad\x01line\n"));
  text::FieldLineReader reader(in, "f.txt");
  ASSERT_TRUE(reader.next());
  try {
    static_cast<void>(reader.next());
    FAIL() << "no InputError";
  } catch (const InputError& error) {
    EXPECT_STREQ(error.what(), "f.txt:2: unexpected byte 0x01");
  }
}

TEST(FieldLineReader, FailNamesTheCurrentLine) {
  std::istringstream in("one\ntwo\n");
  text::FieldLineReader reader(in, "f.txt");
  ASSERT_TRUE(reader.next());
  ASSERT_TRUE(reader.next());
  EXPECT_THROW(reader.fail("a reason"), InputError);
  try {
    reader.fail("a reason");
  } catch (const InputError& error) {
    EXPECT_STREQ(error.what(), "f.txt:2: a reason");
  }
}

}  // namespace
}  // namespace sagmal
