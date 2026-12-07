#include "support/csv_rows.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <utility>

namespace sagmal::testing {

namespace {

// The fields of all lines. A quoted field can hold a comma, a quote ("") and
// a line end.
std::vector<std::vector<std::string>> parse_lines(std::string_view text) {
  std::vector<std::vector<std::string>> lines;
  std::vector<std::string> fields;
  std::string field;
  bool quoted = false;
  bool line_open = false;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (quoted) {
      if (c == '"' && i + 1 < text.size() && text[i + 1] == '"') {
        field += '"';
        ++i;
      } else if (c == '"') {
        quoted = false;
      } else {
        field += c;
      }
      continue;
    }
    line_open = true;
    if (c == '"') {
      quoted = true;
    } else if (c == ',') {
      fields.push_back(std::move(field));
      field.clear();
    } else if (c == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
      // CRLF: the next character ends the line.
    } else if (c == '\n') {
      fields.push_back(std::move(field));
      field.clear();
      lines.push_back(std::move(fields));
      fields.clear();
      line_open = false;
    } else {
      field += c;
    }
  }
  EXPECT_FALSE(quoted) << "the CSV text ends inside a quoted field";
  if (line_open) {
    ADD_FAILURE() << "the last CSV line has no line end";
    fields.push_back(std::move(field));
    lines.push_back(std::move(fields));
  }
  return lines;
}

}  // namespace

std::vector<CsvRow> parse_csv(std::string_view text) {
  const std::vector<std::vector<std::string>> lines = parse_lines(text);
  std::vector<CsvRow> rows;
  if (lines.empty()) {
    ADD_FAILURE() << "the CSV text has no header";
    return rows;
  }
  const std::vector<std::string>& header = lines.front();
  for (std::size_t n = 1; n < lines.size(); ++n) {
    if (lines[n].size() != header.size()) {
      ADD_FAILURE() << "CSV line " << n + 1 << " has " << lines[n].size() << " fields, the header "
                    << header.size();
      continue;
    }
    CsvRow row;
    for (std::size_t k = 0; k < header.size(); ++k) {
      row[header[k]] = lines[n][k];
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

}  // namespace sagmal::testing
