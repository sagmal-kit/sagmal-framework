// Reads the CSV output of a runner for the integration and contract tests
// (docs/architecture.md, 12.5 and 13.7). A field can be in quotes, with ""
// for one quote; lines end with CRLF.

#pragma once

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace sagmal::testing {

// One row: column name to field.
using CsvRow = std::map<std::string, std::string, std::less<>>;

// The rows of a CSV text whose first line is the header. A broken text
// (a row with another field count, an open quote) fails the current test.
[[nodiscard]] std::vector<CsvRow> parse_csv(std::string_view text);

}  // namespace sagmal::testing
