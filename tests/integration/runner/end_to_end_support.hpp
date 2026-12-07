// The common parts of the end-to-end tests of the runner: the program
// sagmal_test_runner as a process. end_to_end_test.cpp tests the kernels;
// end_to_end_cc_test.cpp tests cc, which the public version can hold back
// (ADR-014).

#pragma once

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "support/csv_rows.hpp"
#include "support/process.hpp"
#include "support/temp_dir.hpp"
#include "support/test_data.hpp"

namespace sagmal::testing::end_to_end {

// The path of a graph file in tests/data/graphs.
inline std::string graph_file(std::string_view name) {
  return (test_data_dir() / "graphs" / name).string();
}

// The number of rows for each (mode, status, failure).
inline std::map<std::string, int> outcomes(const std::vector<CsvRow>& rows) {
  std::map<std::string, int> counts;
  for (const CsvRow& row : rows) {
    ++counts[row.at("mode") + " " + row.at("status") + " " + row.at("failure")];
  }
  return counts;
}

class EndToEndTest : public ::testing::Test {
 protected:
  [[nodiscard]] ProcessResult run(const std::vector<std::string>& args) const {
    return run_program(SAGMAL_TEST_RUNNER, args, dir.path());
  }

  // A run whose CSV goes to stdout.
  [[nodiscard]] std::vector<CsvRow> rows_of(const std::vector<std::string>& args,
                                            int expected_code) const {
    const ProcessResult r = run(args);
    EXPECT_EQ(r.code, expected_code) << r.err;
    return parse_csv(r.out);
  }

  TempDir dir;
};

}  // namespace sagmal::testing::end_to_end
