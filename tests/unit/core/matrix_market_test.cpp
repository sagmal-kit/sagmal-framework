// Tests of the Matrix Market reader (docs/architecture.md, 12.3 and 13.21).
// All input is in memory.

#include "sagmal/core/internal/matrix_market.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"
#include "support/csr_compare.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

EntryList read_text(const std::string& content, ValueCheck check = ValueCheck::finite) {
  std::istringstream in(content);
  return read_matrix_market(in, "test.mtx", check);
}

struct AcceptCase {
  std::string name;
  std::string content;
  index_t vertices = 0;
  bool lower_triangle = false;
  std::vector<index_t> rows;
  std::vector<index_t> cols;
  std::vector<weight_t> values;
};

class MatrixMarketAccepts : public ::testing::TestWithParam<AcceptCase> {};

TEST_P(MatrixMarketAccepts, GivesTheEntryList) {
  const AcceptCase& c = GetParam();
  const EntryList list = read_text(c.content);
  EXPECT_EQ(list.vertices, c.vertices);
  EXPECT_EQ(list.lower_triangle, c.lower_triangle);
  EXPECT_EQ(list.rows, c.rows);
  EXPECT_EQ(list.cols, c.cols);
  EXPECT_EQ(list.values, c.values);
}

std::vector<AcceptCase> accept_cases() {
  return {
      {"pattern_general",
       "%%MatrixMarket matrix coordinate pattern general\n3 3 2\n1 2\n3 1\n",
       3,
       false,
       {0, 2},
       {1, 0},
       {}},
      {"pattern_symmetric",
       "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 2\n2 1\n3 3\n",
       3,
       true,
       {1, 2},
       {0, 2},
       {}},
      {"integer_general",
       "%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 2 -7\n",
       2,
       false,
       {0},
       {1},
       {-7.0}},
      {"integer_symmetric",
       "%%MatrixMarket matrix coordinate integer symmetric\n2 2 1\n2 1 4\n",
       2,
       true,
       {1},
       {0},
       {4.0}},
      {"real_general",
       "%%MatrixMarket matrix coordinate real general\n2 2 1\n2 1 1.5e-3\n",
       2,
       false,
       {1},
       {0},
       {1.5e-3}},
      {"real_symmetric",
       "%%MatrixMarket matrix coordinate real symmetric\n2 2 1\n2 2 .5\n",
       2,
       true,
       {1},
       {1},
       {0.5}},
      {"upper_case_words",
       "%%MatrixMarket MATRIX Coordinate REAL General\n2 2 1\n1 2 2\n",
       2,
       false,
       {0},
       {1},
       {2.0}},
      {"crlf",
       "%%MatrixMarket matrix coordinate real general\r\n2 2 1\r\n1 2 3\r\n",
       2,
       false,
       {0},
       {1},
       {3.0}},
      {"tabs",
       "%%MatrixMarket\tmatrix\tcoordinate\tpattern\tgeneral\n\t2 \t2\t1 \n 1\t\t2\t\n",
       2,
       false,
       {0},
       {1},
       {}},
      {"comments_and_blank_lines",
       "%%MatrixMarket matrix coordinate pattern general\n% c\n\n  % c\n2 2 2\n%c\n\n1 2\n \t\n2 "
       "1\n% end\n\n",
       2,
       false,
       {0, 1},
       {1, 0},
       {}},
      {"plus_sign_and_leading_zeros",
       "%%MatrixMarket matrix coordinate real general\n+03 003 +2\n+01 03 +007.50\n003 0001 -0\n",
       3,
       false,
       {0, 2},
       {2, 0},
       {7.5, -0.0}},
      {"zero_size",
       "%%MatrixMarket matrix coordinate pattern general\n0 0 0\n",
       0,
       false,
       {},
       {},
       {}},
      {"vertices_without_entries",
       "%%MatrixMarket matrix coordinate pattern general\n5 5 0\n",
       5,
       false,
       {},
       {},
       {}},
      {"last_line_without_lf",
       "%%MatrixMarket matrix coordinate pattern general\n2 2 1\n2 1",
       2,
       false,
       {1},
       {0},
       {}},
      {"utf8_in_comment",
       "%%MatrixMarket matrix coordinate pattern general\n% Gr\xC3\xB6\xC3\x9F"
       "e \xE2\x9C\x93\n2 2 1\n1 2\n",
       2,
       false,
       {0},
       {1},
       {}},
  };
}

INSTANTIATE_TEST_SUITE_P(MatrixMarket, MatrixMarketAccepts, ::testing::ValuesIn(accept_cases()),
                         [](const auto& test_case) { return test_case.param.name; });

TEST(MatrixMarket, IntegerExactUpTo2Pow53) {
  const EntryList list = read_text(
      "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 2 9007199254740992\n2 1 "
      "-9007199254740992\n");
  ASSERT_EQ(list.values.size(), 2U);
  EXPECT_EQ(list.values[0], 9007199254740992.0);
  EXPECT_EQ(list.values[1], -9007199254740992.0);
  EXPECT_THROW(
      static_cast<void>(read_text(
          "%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 2 -9007199254740993\n")),
      InputError);
}

TEST(MatrixMarket, WeightCheckOnlyWhenRequested) {
  const std::string real =
      "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 2 -1\n2 1 0.5\n";
  const std::string integer = "%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 2 0\n";
  EXPECT_EQ(read_text(real).values, (std::vector<weight_t>{-1.0, 0.5}));
  EXPECT_EQ(read_text(integer).values, (std::vector<weight_t>{0.0}));
  EXPECT_THROW(static_cast<void>(read_text(real, ValueCheck::weight)), InputError);
  EXPECT_THROW(static_cast<void>(read_text(integer, ValueCheck::weight)), InputError);
  const std::string pattern = "%%MatrixMarket matrix coordinate pattern general\n2 2 1\n1 2\n";
  EXPECT_EQ(read_text(pattern, ValueCheck::weight).rows.size(), 1U);
}

// The weights of a file are integers from 1 to 1024 (ADR-005, point 5). A
// real field is accepted when each value is such an integer.
TEST(MatrixMarket, WeightCheckAcceptsIntegersFromOneTo1024) {
  EXPECT_EQ(max_weight, 1024);
  const std::string integer =
      "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 2 1\n2 1 1024\n";
  EXPECT_EQ(read_text(integer, ValueCheck::weight).values, (std::vector<weight_t>{1.0, 1024.0}));
  const std::string real =
      "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 2 3.0\n2 1 1.024e3\n";
  EXPECT_EQ(read_text(real, ValueCheck::weight).values, (std::vector<weight_t>{3.0, 1024.0}));
}

struct RejectCase {
  std::string name;
  std::string content;
  std::uint64_t line = 0;
  std::string reason;
  ValueCheck check = ValueCheck::finite;
};

class MatrixMarketRejects : public ::testing::TestWithParam<RejectCase> {};

TEST_P(MatrixMarketRejects, GivesLineAndReason) {
  const RejectCase& c = GetParam();
  try {
    static_cast<void>(read_text(c.content, c.check));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(error.kind(), PositionKind::line);
    EXPECT_EQ(error.position(), c.line);
    EXPECT_EQ(std::string(error.what()), "test.mtx:" + std::to_string(c.line) + ": " + c.reason);
  }
}

const std::string pattern_header = "%%MatrixMarket matrix coordinate pattern general\n";
const std::string real_header = "%%MatrixMarket matrix coordinate real general\n";
const std::string integer_header = "%%MatrixMarket matrix coordinate integer general\n";

std::vector<RejectCase> reject_cases() {
  const std::string long_comment = "%" + std::string(65536, 'x') + "\n";
  return {
      {"r01_empty", "", 1, "the file is empty"},
      {"r02_no_header", "3 3 0\n", 1, "missing header '%%MatrixMarket'"},
      {"r02_bom", "\xEF\xBB\xBF" + pattern_header + "3 3 0\n", 1,
       "missing header '%%MatrixMarket'"},
      {"r02_one_percent", "%MatrixMarket matrix coordinate pattern general\n", 1,
       "missing header '%%MatrixMarket'"},
      {"r02_space", "%% MatrixMarket matrix coordinate pattern general\n", 1,
       "missing header '%%MatrixMarket'"},
      {"r03_four_fields", "%%MatrixMarket matrix coordinate pattern\n", 1,
       "the header has 4 fields, expected 5"},
      {"r04_object", "%%MatrixMarket vector coordinate pattern general\n", 1,
       "object 'vector' is not supported (supported: matrix)"},
      {"r05_format", "%%MatrixMarket matrix array real general\n", 1,
       "format 'array' is not supported (supported: coordinate)"},
      {"r06_field", "%%MatrixMarket matrix coordinate complex general\n", 1,
       "field 'complex' is not supported (supported: pattern, integer, real)"},
      {"r07_symmetry", "%%MatrixMarket matrix coordinate real hermitian\n", 1,
       "symmetry 'hermitian' is not supported (supported: general, symmetric)"},
      {"r08_no_size_line", pattern_header + "% c\n\n", 4, "the file ends before the size line"},
      {"r09_size_fields", pattern_header + "3 3\n", 2, "the size line has 2 fields, expected 3"},
      {"r10_rows", pattern_header + "3.0 3 0\n", 2, "rows '3.0' is not an integer"},
      {"r10_columns", pattern_header + "3 x 0\n", 2, "columns 'x' is not an integer"},
      {"r10_entries_overflow", pattern_header + "3 3 99999999999999999999\n", 2,
       "entries '99999999999999999999' is not an integer"},
      {"r11_negative", pattern_header + "-1 -1 0\n", 2, "rows -1 is negative"},
      {"r11_negative_entries", pattern_header + "3 3 -2\n", 2, "entries -2 is negative"},
      {"r12_rows_limit", pattern_header + "2147483648 2147483648 0\n", 2,
       "2147483648 rows; the limit is 2147483647"},
      {"r13_entries_limit", pattern_header + "3 3 4611686018427387905\n", 2,
       "4611686018427387905 entries; the limit is 4611686018427387904"},
      {"r14_not_square", pattern_header + "3 4 0\n", 2,
       "a graph must be square: 3 rows, 4 columns"},
      {"r14_rows_for_no_entries", pattern_header + "1048577 1048577 0\n", 2,
       "1048577 rows for an entry count of 0; the limit is 1048576 rows (2^20 and 16 for each "
       "entry)"},
      {"r14_rows_for_one_entry", pattern_header + "2147483647 2147483647 1\n1 2\n", 2,
       "2147483647 rows for an entry count of 1; the limit is 1048592 rows (2^20 and 16 for each "
       "entry)"},
      {"r15_field_count", pattern_header + "3 3 1\n1 2 3\n", 3,
       "the entry has 3 fields, expected 2 for field 'pattern'"},
      {"r15_field_count_real", real_header + "3 3 1\n1 2\n", 3,
       "the entry has 2 fields, expected 3 for field 'real'"},
      {"r16_index_fraction", pattern_header + "3 3 1\n1.5 1\n", 3,
       "row index '1.5' is not an integer"},
      {"r17_index_zero", pattern_header + "3 3 1\n0 1\n", 3, "row index 0 is out of range 1..3"},
      {"r17_column_too_large", pattern_header + "3 3 2\n1 2\n1 4\n", 4,
       "column index 4 is out of range 1..3"},
      {"r18_abc", real_header + "3 3 1\n1 2 abc\n", 3, "value 'abc' is not a decimal number"},
      {"r18_nan", real_header + "3 3 1\n1 2 nan\n", 3, "value 'nan' is not a decimal number"},
      {"r18_inf", real_header + "3 3 1\n1 2 inf\n", 3, "value 'inf' is not a decimal number"},
      {"r18_hex", real_header + "3 3 1\n1 2 0x1p3\n", 3, "value '0x1p3' is not a decimal number"},
      {"r18_comma", real_header + "3 3 1\n1 2 1,5\n", 3, "value '1,5' is not a decimal number"},
      {"r18_e", real_header + "3 3 1\n1 2 1e\n", 3, "value '1e' is not a decimal number"},
      {"r18_double_minus", real_header + "3 3 1\n1 2 --1\n", 3,
       "value '--1' is not a decimal number"},
      {"r18_two_points", real_header + "3 3 1\n1 2 1.5.2\n", 3,
       "value '1.5.2' is not a decimal number"},
      {"r19_overflow", real_header + "3 3 1\n1 2 1e400\n", 3,
       "value '1e400' is out of the range of double"},
      {"r19_negative_overflow", real_header + "3 3 1\n1 2 -1e400\n", 3,
       "value '-1e400' is out of the range of double"},
      {"r19_underflow", real_header + "3 3 1\n1 2 1e-400\n", 3,
       "value '1e-400' is out of the range of double"},
      {"r20_integer_fraction", integer_header + "3 3 1\n1 2 2.5\n", 3,
       "value '2.5' is not an integer"},
      {"r21_integer_too_large", integer_header + "3 3 1\n1 2 9007199254740993\n", 3,
       "integer value 9007199254740993 has no exact double (limit 2^53)"},
      {"r22_symmetric_upper", "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 1\n1 2\n", 3,
       "entry (1, 2) is above the diagonal; a symmetric file stores only the lower triangle"},
      {"r23_too_few", pattern_header + "3 3 3\n1 2\n2 3\n", 5,
       "the file ends after 2 of 3 entries"},
      {"r24_too_many", pattern_header + "3 3 3\n1 2\n2 3\n3 1\n2 1\n", 6,
       "more entries than the size line states (3)"},
      {"r25_long_line", pattern_header + long_comment, 2, "the line is longer than 65536 bytes"},
      {"r26_nul", pattern_header + "3 3 1\n1" + std::string(1, '\0') + "2\n", 3,
       "unexpected byte 0x00"},
      {"r26_bel_in_comment", pattern_header + "% a\a\n", 2, "unexpected byte 0x07"},
      {"r26_cr_inside", pattern_header + "3 3\r 0\n", 2, "unexpected byte 0x0d"},
      {"r26_del", pattern_header + "3 3 0\x7F\n", 2, "unexpected byte 0x7f"},
      {"r27_negative", real_header + "3 3 1\n1 2 -2\n", 3,
       "weight -2 is not an integer from 1 to 1024", ValueCheck::weight},
      {"r27_zero_integer", integer_header + "3 3 1\n1 2 0\n", 3,
       "weight 0 is not an integer from 1 to 1024", ValueCheck::weight},
      {"r27_fraction", real_header + "3 3 1\n1 2 2.5\n", 3,
       "weight 2.5 is not an integer from 1 to 1024", ValueCheck::weight},
      {"r27_too_large_integer", integer_header + "3 3 1\n1 2 1025\n", 3,
       "weight 1025 is not an integer from 1 to 1024", ValueCheck::weight},
      {"r27_too_large_real", real_header + "3 3 1\n1 2 1024.5\n", 3,
       "weight 1024.5 is not an integer from 1 to 1024", ValueCheck::weight},
  };
}

INSTANTIATE_TEST_SUITE_P(MatrixMarket, MatrixMarketRejects, ::testing::ValuesIn(reject_cases()),
                         [](const auto& test_case) { return test_case.param.name; });

TEST(MatrixMarket, HugeNnzDoesNotAllocate) {
  try {
    static_cast<void>(read_text(pattern_header + "3 3 1000000000000000000\n1 2\n2 1\n"));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(error.position(), 5U);
    EXPECT_NE(std::string(error.what()).find("the file ends after 2 of 1000000000000000000"),
              std::string::npos);
  }
}

// The row limit is 2^20 + 16 for each entry. The limit itself is accepted,
// and above 2^27 - 1 entries the limit is not active.
TEST(MatrixMarket, RowLimitBoundaries) {
  EXPECT_EQ(read_text(pattern_header + "1048576 1048576 0\n").vertices, 1048576);
  EXPECT_EQ(read_text(pattern_header + "1048592 1048592 1\n1 2\n").vertices, 1048592);
  try {
    static_cast<void>(read_text(pattern_header + "2147483647 2147483647 134217727\n"));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(error.position(), 3U);  // the size line passed; the entries are missing
  }
}

// A random graph in normal form with n vertices.
NormalForm random_form(Rng& rng, bool with_values) {
  const auto n = static_cast<index_t>(1 + rng.below(12));
  EntryList list;
  list.vertices = n;
  const std::uint64_t count = rng.below(3 * static_cast<std::uint64_t>(n));
  for (std::uint64_t k = 0; k < count; ++k) {
    list.rows.push_back(static_cast<index_t>(rng.below(static_cast<std::uint64_t>(n))));
    list.cols.push_back(static_cast<index_t>(rng.below(static_cast<std::uint64_t>(n))));
    if (with_values) {
      // Many different values, with a sign and a fraction.
      list.values.push_back((static_cast<double>(rng.below(2001)) - 1000.0) / 7.0);
    }
  }
  return normalize(std::move(list)).form;
}

// A test-side writer with random formatting.
class RandomWriter {
 public:
  explicit RandomWriter(Rng& rng) : rng_(&rng) {}

  std::string blanks() {
    std::string result;
    const std::uint64_t count = 1 + rng_->below(3);
    for (std::uint64_t k = 0; k < count; ++k) {
      result.push_back(rng_->below(2) == 0 ? ' ' : '\t');
    }
    return result;
  }

  std::string end_of_line() { return rng_->below(2) == 0 ? "\n" : "\r\n"; }

  std::string word(std::string_view text) {
    std::string result(text);
    for (char& c : result) {
      if (rng_->below(2) == 0 && c >= 'a' && c <= 'z') {
        c = static_cast<char>(c - 'a' + 'A');
      }
    }
    return result;
  }

  std::string number(std::int64_t value) {
    const std::string zeros(rng_->below(3), '0');
    return (rng_->below(4) == 0 ? "+" : "") + zeros + text::format_int(value);
  }

  std::string noise() {
    std::string result;
    while (rng_->below(4) == 0) {
      result += rng_->below(2) == 0 ? blanks() + "% comment" : blanks();
      result += end_of_line();
    }
    return result;
  }

  // Writes the entries in a random order. symmetric: only entries with
  // i >= j are written.
  std::string write(const NormalForm& form, bool symmetric) {
    const auto& s = form.structure;
    std::vector<std::pair<index_t, offset_t>> entries;  // (row, position)
    for (index_t i = 0; i < s.rows(); ++i) {
      for (offset_t k = s.row_ptr()[static_cast<std::size_t>(i)];
           k < s.row_ptr()[static_cast<std::size_t>(i) + 1]; ++k) {
        if (!symmetric || s.col_idx()[static_cast<std::size_t>(k)] < i) {
          entries.emplace_back(i, k);
        }
      }
    }
    for (std::size_t k = entries.size(); k > 1; --k) {
      std::swap(entries[k - 1], entries[rng_->below(k)]);
    }
    const bool values = !form.values.empty();
    std::string out = "%%MatrixMarket" + blanks() + word("matrix") + blanks() + word("coordinate") +
                      blanks() + word(values ? "real" : "pattern") + blanks() +
                      word(symmetric ? "symmetric" : "general") + end_of_line();
    out += noise();
    out += number(s.rows()) + blanks() + number(s.cols()) + blanks() +
           number(static_cast<std::int64_t>(entries.size())) + end_of_line();
    for (const auto& [row, k] : entries) {
      out += noise();
      out += blanks() + number(row + 1) + blanks() +
             number(s.col_idx()[static_cast<std::size_t>(k)] + 1);
      if (values) {
        out += blanks() + text::format_real(form.values[static_cast<std::size_t>(k)]);
      }
      out += end_of_line();
    }
    out += noise();
    if (rng_->below(2) == 0 && out.back() == '\n') {
      out.pop_back();
      if (!out.empty() && out.back() == '\r') {
        out.pop_back();
      }
    }
    return out;
  }

 private:
  Rng* rng_;
};

TEST(MatrixMarket, PropertyRoundTripRandomFormatting) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (int round = 0; round < 20; ++round) {
      const NormalForm form = random_form(rng, round % 2 == 1);
      RandomWriter writer(rng);
      const std::string content = writer.write(form, false);
      const NormalForm back = normalize(read_text(content)).form;
      EXPECT_TRUE(testing::same_form(back, form)) << content;
      EXPECT_EQ(graph_hash(back.structure, back.values), graph_hash(form.structure, form.values));
    }
  }
}

TEST(MatrixMarket, PropertySymmetricAndGeneralWritingAgree) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (int round = 0; round < 20; ++round) {
      const NormalForm form = make_undirected(random_form(rng, round % 2 == 1)).form;
      RandomWriter writer(rng);
      const NormalForm general = normalize(read_text(writer.write(form, false))).form;
      const NormalForm symmetric = normalize(read_text(writer.write(form, true))).form;
      EXPECT_TRUE(testing::same_form(general, form));
      EXPECT_TRUE(testing::same_form(symmetric, form));
    }
  }
}

std::string mutate(std::string content, Rng& rng) {
  const std::uint64_t kind = rng.below(6);
  const std::size_t size = content.size();
  const std::size_t at = size == 0 ? 0 : static_cast<std::size_t>(rng.below(size));
  const auto byte = static_cast<char>(rng.below(256));
  if (kind == 0 && size > 0) {
    content.erase(at, 1);
  } else if (kind == 1) {
    content.insert(at, 1, byte);
  } else if (kind == 2 && size > 0) {
    content[at] = byte;
  } else if (kind == 3 || kind == 4) {
    const std::size_t begin =
        content.rfind('\n', at) == std::string::npos ? 0 : content.rfind('\n', at) + 1;
    const std::size_t end = content.find('\n', at);
    const std::size_t length = (end == std::string::npos ? size : end + 1) - begin;
    if (kind == 3) {
      content.insert(begin, content.substr(begin, length));
    } else {
      content.erase(begin, length);
    }
  } else {
    content.resize(at);
  }
  return content;
}

TEST(MatrixMarket, PropertyMutationsNeverCrash) {
  const std::string base =
      real_header + "% comment\n4 4 5\n1 2 1.5\n2 1 -2\n3 4 1e3\n4 4 7\n4 1 2\n";
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (int round = 0; round < 200; ++round) {
      std::string content = base;
      const std::uint64_t steps = 1 + rng.below(3);
      for (std::uint64_t k = 0; k < steps; ++k) {
        content = mutate(content, rng);
      }
      for (const ValueCheck check : {ValueCheck::finite, ValueCheck::weight}) {
        try {
          static_cast<void>(read_text(content, check));
        } catch (const InputError& error) {
          // A refusal is a correct result. It names the file.
          EXPECT_EQ(std::string(error.what()).rfind("test.mtx:", 0), 0U);
        } catch (const std::exception& error) {
          ADD_FAILURE() << "unexpected exception: " << error.what() << "\ninput:\n" << content;
        }
      }
    }
  }
}

// The matrix of a small kernel case (docs/architecture.md, 13.21).

CsrMatrix<weight_t> read_case(const std::string& content) {
  std::istringstream in(content);
  return read_matrix_market_matrix(in, "case.mtx");
}

std::string case_error(const std::string& content) {
  try {
    static_cast<void>(read_case(content));
  } catch (const InputError& error) {
    return error.what();
  }
  return "no error";
}

TEST(MatrixMarketMatrix, WideWithDiagonalSorted) {
  const auto matrix = read_case(
      "%%MatrixMarket matrix coordinate integer general\n"
      "% a comment\n"
      "3 7 4\n"
      "2 7 5\n"
      "1 1 3\n"
      "2 2 1024\n"
      "1 4 1\n");
  EXPECT_EQ(matrix.rows(), 3);
  EXPECT_EQ(matrix.cols(), 7);
  EXPECT_EQ(std::vector<offset_t>(matrix.row_ptr().begin(), matrix.row_ptr().end()),
            (std::vector<offset_t>{0, 2, 4, 4}));
  EXPECT_EQ(std::vector<index_t>(matrix.col_idx().begin(), matrix.col_idx().end()),
            (std::vector<index_t>{0, 3, 1, 6}));
  EXPECT_EQ(std::vector<weight_t>(matrix.values().begin(), matrix.values().end()),
            (std::vector<weight_t>{3, 1, 1024, 5}));
}

TEST(MatrixMarketMatrix, TallAndRealField) {
  const auto matrix =
      read_case("%%MatrixMarket matrix coordinate real general\n7 3 2\n7 3 2.0\n1 1 1e2\n");
  EXPECT_EQ(matrix.rows(), 7);
  EXPECT_EQ(matrix.cols(), 3);
  EXPECT_EQ(matrix.entries(), 2);
  EXPECT_EQ(matrix.values()[0], 100.0);
  EXPECT_EQ(matrix.values()[1], 2.0);
}

TEST(MatrixMarketMatrix, NoRowsAndNoColumns) {
  const auto no_rows = read_case("%%MatrixMarket matrix coordinate integer general\n0 4 0\n");
  EXPECT_EQ(no_rows.rows(), 0);
  EXPECT_EQ(no_rows.cols(), 4);
  EXPECT_EQ(no_rows.row_ptr().size(), 1U);
  const auto no_columns = read_case("%%MatrixMarket matrix coordinate integer general\n3 0 0\n");
  EXPECT_EQ(no_columns.rows(), 3);
  EXPECT_EQ(no_columns.cols(), 0);
  EXPECT_EQ(no_columns.entries(), 0);
  EXPECT_EQ(no_columns.row_ptr().size(), 4U);
}

TEST(MatrixMarketMatrix, SymmetricMirrorsOffDiagonal) {
  const auto matrix =
      read_case("%%MatrixMarket matrix coordinate integer symmetric\n3 3 3\n1 1 7\n3 1 2\n3 2 4\n");
  EXPECT_EQ(std::vector<offset_t>(matrix.row_ptr().begin(), matrix.row_ptr().end()),
            (std::vector<offset_t>{0, 2, 3, 5}));
  EXPECT_EQ(std::vector<index_t>(matrix.col_idx().begin(), matrix.col_idx().end()),
            (std::vector<index_t>{0, 2, 2, 0, 1}));
  EXPECT_EQ(std::vector<weight_t>(matrix.values().begin(), matrix.values().end()),
            (std::vector<weight_t>{7, 2, 4, 2, 4}));
}

TEST(MatrixMarketMatrix, Refusals) {
  const std::string head = "%%MatrixMarket matrix coordinate integer general\n";
  EXPECT_EQ(case_error(head + "3 3 2\n2 3 1\n2 3 5\n"),
            "case.mtx:4: entry (2, 3) occurs two times");
  EXPECT_EQ(case_error(head + "2 2 1\n1 1 2.5\n"), "case.mtx:3: value '2.5' is not an integer");
  EXPECT_EQ(case_error("%%MatrixMarket matrix coordinate real general\n2 2 1\n1 1 2.5\n"),
            "case.mtx:3: weight 2.5 is not an integer from 1 to 1024");
  EXPECT_EQ(case_error(head + "2 2 1\n1 1 0\n"),
            "case.mtx:3: weight 0 is not an integer from 1 to 1024");
  EXPECT_EQ(case_error(head + "2 2 1\n1 1 1025\n"),
            "case.mtx:3: weight 1025 is not an integer from 1 to 1024");
  EXPECT_EQ(case_error("%%MatrixMarket matrix coordinate integer symmetric\n3 7 0\n"),
            "case.mtx:2: a symmetric matrix must be square: 3 rows, 7 columns");
  EXPECT_EQ(case_error("%%MatrixMarket matrix coordinate pattern general\n2 2 1\n1 1\n"),
            "case.mtx:1: field 'pattern' has no values; the matrix of a kernel case needs the "
            "field integer or real");
  EXPECT_EQ(case_error(head + "3 7 1\n1 8 1\n"), "case.mtx:3: column index 8 is out of range 1..7");
  EXPECT_EQ(case_error(head + "3 7 1\n4 1 1\n"), "case.mtx:3: row index 4 is out of range 1..3");
  EXPECT_EQ(case_error(head + "3 7 2\n1 1 1\n"), "case.mtx:4: the file ends after 1 of 2 entries");
}

TEST(MatrixMarketMatrix, GraphReaderStillNeedsSquare) {
  std::istringstream in("%%MatrixMarket matrix coordinate integer general\n3 7 0\n");
  EXPECT_THROW(static_cast<void>(read_matrix_market(in, "g.mtx", ValueCheck::finite)), InputError);
}
}  // namespace
}  // namespace sagmal
