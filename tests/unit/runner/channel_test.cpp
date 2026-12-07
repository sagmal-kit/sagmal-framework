// Unit tests of the worker channel (docs/architecture.md, 13.6): the message
// format, the broken forms, the line splitting and the 1 MiB limit.

#include "runner/channel.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "support/optional_value.hpp"

namespace sagmal {
namespace {

TEST(Channel, TagNames) {
  EXPECT_EQ(message_tag_name(MessageTag::hello), "hello");
  EXPECT_EQ(message_tag_name(MessageTag::identity), "identity");
  EXPECT_EQ(message_tag_name(MessageTag::row), "row");
  EXPECT_EQ(message_tag_name(MessageTag::end), "end");
}

TEST(Channel, EncodeIsOneLineWithTabs) {
  const std::vector<std::string> fields{"3", "a b", ""};
  EXPECT_EQ(encode_message(MessageTag::row, fields), "row\t3\ta b\t\n");
  EXPECT_EQ(encode_message(MessageTag::end, {}), "end\n");
}

TEST(Channel, RoundTripOfEachTag) {
  const std::vector<std::pair<MessageTag, std::vector<std::string>>> messages{
      {MessageTag::hello, {"1", "spmv", "main", "kokkos", "OpenMP"}},
      {MessageTag::identity, {"g.mtx", "file", "", "00000000000000ff", "4", "8", "2", ""}},
      {MessageTag::begin, {"0"}},
      {MessageTag::row, {"0", "1", "x"}},
      {MessageTag::warn, {"careful"}},
      {MessageTag::fail, {"wrong"}},
      {MessageTag::stop, {"input", "g.mtx: broken"}},
      {MessageTag::end, {}}};
  for (const auto& [tag, fields] : messages) {
    std::string line = encode_message(tag, fields);
    ASSERT_EQ(line.back(), '\n');
    line.pop_back();
    const auto decoded = decode_message(line);
    ASSERT_TRUE(decoded.has_value()) << line;
    EXPECT_EQ(testing::value_of(decoded).tag, tag);
    EXPECT_EQ(testing::value_of(decoded).fields, fields);
  }
}

TEST(Channel, ControlBytesInAFieldBecomeSpaces) {
  const std::vector<std::string> fields{"a\tb\rc\nd"};
  std::string line = encode_message(MessageTag::warn, fields);
  line.pop_back();
  EXPECT_EQ(line.find('\r'), std::string::npos);
  const auto decoded = decode_message(line);
  ASSERT_TRUE(decoded.has_value());
  EXPECT_EQ(testing::value_of(decoded).fields.at(0), "a b c d");
}

TEST(Channel, InvalidUtf8BecomesQuestionMark) {
  const std::vector<std::string> fields{
      "a\xff"
      "b"};
  std::string line = encode_message(MessageTag::fail, fields);
  line.pop_back();
  EXPECT_EQ(testing::value_of(decode_message(line)).fields.at(0), "a?b");
}

TEST(Channel, BrokenForms) {
  for (const std::string line : {"", "nothing", "HELLO\t1\ta\tb\tc\td", "hello\t1\tspmv",
                                 "identity\ta", "begin", "begin\t1\t2", "row", "warn", "warn\ta\tb",
                                 "stop\tinput", "end\tx", "end\t", "begin\t1\r"}) {
    EXPECT_FALSE(decode_message(line).has_value()) << line;
  }
}

TEST(Channel, RowNeedsOneField) {
  EXPECT_TRUE(decode_message("row\t0").has_value());
  EXPECT_TRUE(decode_message("row\t0\t\t\t").has_value());
  EXPECT_EQ(testing::value_of(decode_message("row\t0\t\t\t")).fields.size(), 4U);
}

TEST(Channel, LongLineIsRefused) {
  std::string line = "warn\t";
  line.append(limits::max_channel_line, 'x');
  EXPECT_FALSE(decode_message(line).has_value());
}

TEST(Channel, FieldTextIsTheCsvText) {
  EXPECT_EQ(channel_field(CsvField{}), "");
  EXPECT_EQ(channel_field(CsvField{std::int64_t{-4}}), "-4");
  EXPECT_EQ(channel_field(CsvField{std::numeric_limits<std::uint64_t>::max()}),
            "18446744073709551615");
  EXPECT_EQ(channel_field(CsvField{0.1}), format_csv_field(CsvField{0.1}));
  // A text keeps its comma and quote: the CSV writer adds the quotes.
  EXPECT_EQ(channel_field(CsvField{std::string("a,\"b\"")}), "a,\"b\"");
  EXPECT_EQ(channel_field(CsvField{std::string("a\tb")}), "a b");
}

TEST(Channel, CsvTextOfAChannelFieldIsTheDirectText) {
  for (const CsvField& field :
       {CsvField{}, CsvField{std::int64_t{7}}, CsvField{2.5}, CsvField{1e-300},
        CsvField{std::string("x,y")}, CsvField{std::string("q\"")}}) {
    EXPECT_EQ(format_csv_field(csv_field_of(channel_field(field))), format_csv_field(field));
  }
  EXPECT_EQ(csv_field_of("").kind, CsvField::Kind::empty);
}

TEST(LineBuffer, SplitsLinesAcrossChunks) {
  LineBuffer buffer;
  buffer.append("hel");
  EXPECT_FALSE(buffer.next_line().has_value());
  buffer.append("lo\nbe");
  EXPECT_EQ(buffer.next_line(), std::optional<std::string>("hello"));
  EXPECT_FALSE(buffer.next_line().has_value());
  buffer.append("gin\t0\n\nend\n");
  EXPECT_EQ(buffer.next_line(), std::optional<std::string>("begin\t0"));
  EXPECT_EQ(buffer.next_line(), std::optional<std::string>(""));
  EXPECT_EQ(buffer.next_line(), std::optional<std::string>("end"));
  EXPECT_FALSE(buffer.next_line().has_value());
  EXPECT_EQ(buffer.pending(), 0U);
}

TEST(LineBuffer, KeepsALastLineWithoutLf) {
  LineBuffer buffer;
  buffer.append("end\nrow\t0");
  EXPECT_EQ(buffer.next_line(), std::optional<std::string>("end"));
  EXPECT_FALSE(buffer.next_line().has_value());
  EXPECT_EQ(buffer.pending(), 5U);
}

TEST(LineBuffer, OverLongLineComesOutBrokenAndIsSkipped) {
  LineBuffer buffer;
  buffer.append("warn\t");
  buffer.append(std::string(limits::max_channel_line, 'x'));
  const auto first = buffer.next_line();
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(testing::value_of(first).size(), limits::max_channel_line + 1);
  EXPECT_FALSE(decode_message(testing::value_of(first)).has_value());
  buffer.append("yyy\nend\n");
  EXPECT_EQ(buffer.next_line(), std::optional<std::string>("end"));
}

TEST(LineBuffer, LineAtTheLimitIsKept) {
  LineBuffer buffer;
  std::string line = "warn\t";
  line.append(limits::max_channel_line - line.size(), 'x');
  buffer.append(line + "\n");
  const auto out = buffer.next_line();
  ASSERT_TRUE(out.has_value());
  EXPECT_EQ(testing::value_of(out).size(), limits::max_channel_line);
  EXPECT_TRUE(decode_message(testing::value_of(out)).has_value());
}

}  // namespace
}  // namespace sagmal
