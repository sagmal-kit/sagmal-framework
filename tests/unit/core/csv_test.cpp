// Unit tests of the CSV writer (docs/architecture.md, 12.5).

#include "sagmal/core/internal/csv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/random.hpp"
#include "support/failing_streambuf.hpp"
#include "support/seeds.hpp"

namespace {

using sagmal::AppendCheck;
using sagmal::check_existing_csv;
using sagmal::CsvField;
using sagmal::CsvHeader;
using sagmal::CsvStreamWriter;
using sagmal::format_csv_field;

std::vector<std::string> two_columns() { return {"part", "time_s"}; }

TEST(CsvField, Formats) {
  EXPECT_EQ(format_csv_field(CsvField{}), "");
  EXPECT_EQ(format_csv_field(CsvField{std::numeric_limits<std::int64_t>::min()}),
            "-9223372036854775808");
  EXPECT_EQ(format_csv_field(CsvField{std::numeric_limits<std::int64_t>::max()}),
            "9223372036854775807");
  EXPECT_EQ(format_csv_field(CsvField{std::numeric_limits<std::uint64_t>::max()}),
            "18446744073709551615");
  EXPECT_EQ(format_csv_field(CsvField{0.1}), "0.10000000000000001");
  EXPECT_EQ(format_csv_field(CsvField{1.5}), "1.5");
  EXPECT_EQ(format_csv_field(CsvField{std::numeric_limits<double>::quiet_NaN()}), "nan");
  EXPECT_EQ(format_csv_field(CsvField{std::numeric_limits<double>::infinity()}), "inf");
  EXPECT_EQ(format_csv_field(CsvField{-std::numeric_limits<double>::infinity()}), "-inf");
  EXPECT_EQ(format_csv_field(CsvField{-0.0}), "-0");
  EXPECT_EQ(format_csv_field(CsvField{std::string("plain")}), "plain");
}

TEST(CsvField, QuotesCommaAndQuote) {
  EXPECT_EQ(format_csv_field(CsvField{std::string("a,b")}), "\"a,b\"");
  EXPECT_EQ(format_csv_field(CsvField{std::string("say \"hi\"")}), "\"say \"\"hi\"\"\"");
  EXPECT_EQ(format_csv_field(CsvField{std::string("a b")}), "a b");
}

TEST(CsvField, ControlBytesBecomeSpaces) {
  EXPECT_EQ(format_csv_field(CsvField{std::string("a\r\nb\tc\x7F")}), "a  b c ");
  EXPECT_EQ(format_csv_field(CsvField{std::string("x\0y", 3)}), "x y");
}

TEST(CsvField, InvalidUtf8Replaced) {
  EXPECT_EQ(format_csv_field(CsvField{std::string("a\xFF"
                                                  "b")}),
            "a?b");
  EXPECT_EQ(format_csv_field(CsvField{std::string("\xC3\xA9")}), "\xC3\xA9");
}

TEST(CsvHeader, RejectsBadNames) {
  const std::vector<std::string> good{"part", "graph_hash"};
  EXPECT_EQ(sagmal::csv_header_line(good), "part,graph_hash");
  const std::vector<std::vector<std::string>> bad{
      {"Part"}, {""}, {"part", "part"}, {}, {"part", "time s"}};
  for (const auto& columns : bad) {
    EXPECT_THROW(static_cast<void>(sagmal::csv_header_line(columns)), std::invalid_argument);
    std::ostringstream out;
    EXPECT_THROW(CsvStreamWriter(out, "standard output", columns, CsvHeader::write),
                 std::invalid_argument);
  }
}

TEST(CsvStream, HeaderThenRowsWithCrlf) {
  std::ostringstream out;
  CsvStreamWriter writer(out, "standard output", two_columns(), CsvHeader::write);
  writer.write_row(std::vector<CsvField>{std::string("spmv"), 0.5});
  writer.write_row(std::vector<CsvField>{std::string("a,b"), CsvField{}});
  EXPECT_EQ(out.str(), "part,time_s\r\nspmv,0.5\r\n\"a,b\",\r\n");
  ASSERT_EQ(writer.columns().size(), 2U);
  EXPECT_EQ(writer.columns()[1], "time_s");
}

TEST(CsvStream, OmitHeader) {
  std::ostringstream out;
  CsvStreamWriter writer(out, "standard output", two_columns(), CsvHeader::omit);
  EXPECT_EQ(out.str(), "");
  writer.write_row(std::vector<CsvField>{std::string("x"), std::int64_t{3}});
  EXPECT_EQ(out.str(), "x,3\r\n");
}

TEST(CsvStream, FieldCountMismatchThrows) {
  std::ostringstream out;
  CsvStreamWriter writer(out, "standard output", two_columns(), CsvHeader::omit);
  EXPECT_THROW(writer.write_row(std::vector<CsvField>{std::string("x")}), std::invalid_argument);
  EXPECT_THROW(writer.write_row(std::vector<CsvField>{CsvField{}, CsvField{}, CsvField{}}),
               std::invalid_argument);
  EXPECT_EQ(out.str(), "");
}

TEST(CsvStream, FlushAfterEachRow) {
  sagmal::testing::FailingStreambuf buffer;
  std::ostream out(&buffer);
  CsvStreamWriter writer(out, "standard output", two_columns(), CsvHeader::write);
  EXPECT_EQ(buffer.syncs(), 1);
  writer.write_row(std::vector<CsvField>{std::string("a"), 1.0});
  EXPECT_EQ(buffer.syncs(), 2);
  writer.write_row(std::vector<CsvField>{std::string("b"), 2.0});
  EXPECT_EQ(buffer.syncs(), 3);
  EXPECT_EQ(buffer.written(), "part,time_s\r\na,1\r\nb,2\r\n");
}

TEST(CsvStream, WriteFailureIsIoError) {
  sagmal::testing::FailingStreambuf buffer;
  std::ostream out(&buffer);
  CsvStreamWriter writer(out, "results.csv", two_columns(), CsvHeader::omit);
  buffer.fail_writes(true);
  try {
    writer.write_row(std::vector<CsvField>{std::string("a"), 1.0});
    FAIL() << "no IoError";
  } catch (const sagmal::IoError& error) {
    EXPECT_STREQ(error.what(), "results.csv: cannot write a row");
  }
}

TEST(CheckExistingCsv, EmptyEqualDifferentIncomplete) {
  std::istringstream empty("");
  EXPECT_EQ(check_existing_csv(empty, "r.csv", "a,b"), AppendCheck::write_header);
  std::istringstream equal("a,b\r\n1,2\r\n");
  EXPECT_EQ(check_existing_csv(equal, "r.csv", "a,b"), AppendCheck::append);
  std::istringstream header_only("a,b\n");
  EXPECT_EQ(check_existing_csv(header_only, "r.csv", "a,b"), AppendCheck::append);
  std::istringstream different("a,c\r\n1,2\r\n");
  try {
    static_cast<void>(check_existing_csv(different, "r.csv", "a,b"));
    FAIL() << "no InputError";
  } catch (const sagmal::InputError& error) {
    EXPECT_EQ(error.kind(), sagmal::PositionKind::line);
    EXPECT_EQ(error.position(), 1U);
    EXPECT_STREQ(error.what(),
                 "r.csv:1: the header differs from the columns of this run; use another file");
  }
  for (const char* text : {"a,b\r\n1,2", "a,b", "a,b\r\n1,2\r"}) {
    std::istringstream incomplete(text);
    try {
      static_cast<void>(check_existing_csv(incomplete, "r.csv", "a,b"));
      FAIL() << "no InputError for " << text;
    } catch (const sagmal::InputError& error) {
      EXPECT_EQ(error.kind(), sagmal::PositionKind::none);
      EXPECT_STREQ(error.what(), "r.csv: the last row is not complete; repair or remove the file");
    }
  }
}

TEST(CheckExistingCsv, AcceptsCrlfHeader) {
  std::istringstream crlf("a,b\r\n");
  EXPECT_EQ(check_existing_csv(crlf, "r.csv", "a,b"), AppendCheck::append);
  // A stream that cannot seek is read to its end.
  sagmal::testing::FailingStreambuf buffer("a,b\r\n1,2\r\n");
  std::istream in(&buffer);
  EXPECT_EQ(check_existing_csv(in, "r.csv", "a,b"), AppendCheck::append);
}

TEST(CheckExistingCsv, ReadFailureIsIoError) {
  sagmal::testing::FailingStreambuf buffer("a,b\r\n1,2\r\n", 3);
  std::istream in(&buffer);
  try {
    static_cast<void>(check_existing_csv(in, "r.csv", "a,b"));
    FAIL() << "no IoError";
  } catch (const sagmal::IoError& error) {
    EXPECT_STREQ(error.what(), "r.csv: read failed");
  }
}

TEST(FormatExtra, OrderAndRefusals) {
  using Pairs = std::vector<std::pair<std::string, std::string>>;
  EXPECT_EQ(sagmal::format_extra(Pairs{}), "");
  EXPECT_EQ(sagmal::format_extra(Pairs{{"z", "1"}, {"a", "x y"}, {"t_build_s", "0.5"}}),
            "z=1;a=x y;t_build_s=0.5");
  for (const Pairs& bad : {Pairs{{"Bad", "1"}}, Pairs{{"", "1"}}, Pairs{{"k", "a;b"}},
                           Pairs{{"k", "a=b"}}, Pairs{{"k", "a\nb"}}}) {
    EXPECT_THROW(static_cast<void>(sagmal::format_extra(bad)), std::invalid_argument);
  }
}

// A test-side RFC 4180 parser for one line without the line end.
std::vector<std::string> parse_csv_line(const std::string& line) {
  std::vector<std::string> fields(1);
  bool quoted = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quoted) {
      if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
        fields.back().push_back('"');
        ++i;
      } else if (c == '"') {
        quoted = false;
      } else {
        fields.back().push_back(c);
      }
    } else if (c == '"') {
      quoted = true;
    } else if (c == ',') {
      fields.emplace_back();
    } else {
      fields.back().push_back(c);
    }
  }
  return fields;
}

TEST(Csv, PropertyRandomStringsRoundTrip) {
  const std::vector<std::string> alphabet{"a", ",", "\"", " ", "\xC3\xA9"};
  for (const std::uint64_t seed : sagmal::testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    sagmal::Rng rng(seed);
    for (int round = 0; round < 50; ++round) {
      std::vector<std::string> values(3);
      std::vector<CsvField> row;
      for (std::string& value : values) {
        const std::uint64_t length = rng.below(12);
        for (std::uint64_t i = 0; i < length; ++i) {
          value += alphabet[rng.below(alphabet.size())];
        }
        row.emplace_back(value);
      }
      EXPECT_EQ(parse_csv_line(sagmal::csv_row_line(row)), values);
    }
  }
}

TEST(CsvFieldText, StepsOneAndTwoOnly) {
  EXPECT_EQ(sagmal::csv_field_text("a\tb\rc\nd\x7f"
                                   "e"),
            "a b c d e");
  EXPECT_EQ(sagmal::csv_field_text("\xe2\x82x"), "?x");
  EXPECT_EQ(sagmal::csv_field_text("\xc0\xaf"), "??");
  // No quotes: the channel splits at TAB, not at ','.
  EXPECT_EQ(sagmal::csv_field_text("a,\"b\""), "a,\"b\"");
  EXPECT_EQ(sagmal::csv_field_text("caf\xc3\xa9"), "caf\xc3\xa9");
  EXPECT_EQ(sagmal::csv_field_text(""), "");
}

TEST(CsvFieldText, FormatCsvFieldUsesIt) {
  EXPECT_EQ(format_csv_field(CsvField{std::string("a\tb,c")}), "\"a b,c\"");
}
}  // namespace
