// The channel between worker and supervisor (docs/architecture.md, 13.6).

#include "runner/channel.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"

namespace sagmal {

namespace {

constexpr std::array<std::string_view, 8> tag_names{"hello", "identity", "begin", "row",
                                                    "warn",  "fail",     "stop",  "end"};

// The field count of each tag; -1: at least one (row, 13.6).
constexpr std::array<int, 8> tag_fields{5, 8, 1, -1, 1, 1, 2, 0};

}  // namespace

std::string_view message_tag_name(MessageTag tag) noexcept {
  return tag_names.at(static_cast<std::size_t>(tag));
}

std::string encode_message(MessageTag tag, std::span<const std::string> fields) {
  std::string line(message_tag_name(tag));
  for (const std::string& field : fields) {
    line.push_back('\t');
    line += csv_field_text(field);
  }
  line.push_back('\n');
  return line;
}

std::optional<ChannelMessage> decode_message(std::string_view line) {
  if (line.size() > limits::max_channel_line) {
    return std::nullopt;
  }
  std::vector<std::string> parts;
  std::size_t start = 0;
  while (true) {
    const std::size_t tab = line.find('\t', start);
    parts.emplace_back(line.substr(start, tab == std::string_view::npos ? tab : tab - start));
    if (tab == std::string_view::npos) {
      break;
    }
    start = tab + 1;
  }
  for (const std::string& part : parts) {
    if (part.find_first_of("\r\n") != std::string::npos) {
      return std::nullopt;
    }
  }
  const auto* const found = std::find(tag_names.begin(), tag_names.end(), parts.front());
  if (found == tag_names.end()) {
    return std::nullopt;
  }
  const auto index = static_cast<std::size_t>(found - tag_names.begin());
  const int expected = tag_fields.at(index);
  const std::size_t count = parts.size() - 1;
  if ((expected < 0 && count < 1) ||
      (expected >= 0 && count != static_cast<std::size_t>(expected))) {
    return std::nullopt;
  }
  ChannelMessage message;
  message.tag = static_cast<MessageTag>(index);
  message.fields.assign(std::make_move_iterator(parts.begin() + 1),
                        std::make_move_iterator(parts.end()));
  return message;
}

std::string channel_field(const CsvField& field) {
  if (field.kind == CsvField::Kind::text) {
    return csv_field_text(field.text);
  }
  return format_csv_field(field);
}

CsvField csv_field_of(std::string_view text) {
  if (text.empty()) {
    return {};
  }
  return std::string(text);
}

void LineBuffer::append(std::string_view bytes) {
  if (start_ > 0 && start_ >= buffer_.size() / 2) {
    buffer_.erase(0, start_);
    start_ = 0;
  }
  buffer_ += bytes;
}

std::optional<std::string> LineBuffer::next_line() {
  while (true) {
    const std::size_t lf = buffer_.find('\n', start_);
    if (skipping_) {
      if (lf == std::string::npos) {
        buffer_.clear();
        start_ = 0;
        return std::nullopt;
      }
      start_ = lf + 1;
      skipping_ = false;
      continue;
    }
    const std::size_t end = lf == std::string::npos ? buffer_.size() : lf;
    if (end - start_ > limits::max_channel_line) {
      // An over-long line: its first max_channel_line + 1 bytes, which
      // decode_message refuses; the rest up to its LF is dropped.
      std::string line = buffer_.substr(start_, limits::max_channel_line + 1);
      if (lf == std::string::npos) {
        buffer_.clear();
        start_ = 0;
        skipping_ = true;
      } else {
        start_ = lf + 1;
      }
      return line;
    }
    if (lf == std::string::npos) {
      return std::nullopt;
    }
    std::string line = buffer_.substr(start_, lf - start_);
    start_ = lf + 1;
    return line;
  }
}

std::size_t LineBuffer::pending() const noexcept { return buffer_.size() - start_; }

}  // namespace sagmal
