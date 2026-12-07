// The channel between worker and supervisor (docs/architecture.md, 13.6;
// ADR-009, point 1). A message is one line: fields separated by TAB, ended
// by LF. Each field is the text of csv_field_text, so it has no TAB, CR or
// LF.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/csv.hpp"

namespace sagmal {

inline constexpr int channel_protocol_version = 1;

// The tags of 13.6.
enum class MessageTag : std::uint8_t { hello, identity, begin, row, warn, fail, stop, end };

// "hello", "identity", "begin", "row", "warn", "fail", "stop" or "end".
[[nodiscard]] std::string_view message_tag_name(MessageTag tag) noexcept;

struct ChannelMessage {
  MessageTag tag = MessageTag::end;
  std::vector<std::string> fields;  // the fields after the tag
};

// One line with its LF. Each field goes through csv_field_text.
[[nodiscard]] std::string encode_message(MessageTag tag, std::span<const std::string> fields);

// The message of one line without its LF. No value for a broken line: an
// unknown tag, a field count that does not fit the tag, or a line longer
// than limits::max_channel_line (13.6). The field count of `row` depends on
// the part; the supervisor checks it.
[[nodiscard]] std::optional<ChannelMessage> decode_message(std::string_view line);

// The channel text of one CSV field (13.6): empty for an empty field, the
// number text of 12.4 and 12.5, or csv_field_text of a text. The CSV writer
// gives the same text for the field that the supervisor makes of it.
[[nodiscard]] std::string channel_field(const CsvField& field);

// The inverse on the side of the supervisor: the empty text gives an empty
// field, each other text a text field (13.6).
[[nodiscard]] CsvField csv_field_of(std::string_view text);

// Splits the bytes of the channel into lines (13.6). A line longer than
// limits::max_channel_line comes out as its first max_channel_line + 1
// bytes, which decode_message refuses. The bytes after the last LF are kept
// until more bytes come; at the end of the channel they are discarded.
class LineBuffer {
 public:
  void append(std::string_view bytes);
  // The next complete line without its LF; no value if none is complete.
  [[nodiscard]] std::optional<std::string> next_line();
  // The bytes after the last LF.
  [[nodiscard]] std::size_t pending() const noexcept;

 private:
  std::string buffer_;
  std::size_t start_ = 0;
  bool skipping_ = false;  // the rest of an over-long line is dropped up to its LF
};

}  // namespace sagmal
