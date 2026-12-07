// Tests of the Matrix Market reader with the broken files on disk
// (docs/architecture.md, 12.3).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <memory>
#include <string>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "support/test_data.hpp"

namespace sagmal {
namespace {

std::filesystem::path broken_file(const std::string& name) {
  return testing::test_data_dir() / "broken" / "mtx" / name;
}

EntryList read_file(const std::filesystem::path& file, ValueCheck check) {
  const FileSystemOpener opener;
  const std::unique_ptr<std::istream> in = opener.open(file);
  return read_matrix_market(*in, display_name(file), check);
}

struct BrokenCase {
  std::string file;
  std::uint64_t line = 0;
  std::string reason;
  ValueCheck check = ValueCheck::finite;
};

class MatrixMarketFiles : public ::testing::TestWithParam<BrokenCase> {};

TEST_P(MatrixMarketFiles, BrokenFiles) {
  const BrokenCase& c = GetParam();
  try {
    static_cast<void>(read_file(broken_file(c.file), c.check));
    FAIL() << "no error for " << c.file;
  } catch (const InputError& error) {
    const std::string message = error.what();
    EXPECT_EQ(error.kind(), PositionKind::line);
    EXPECT_EQ(error.position(), c.line);
    EXPECT_EQ(message.rfind(c.file + ":" + std::to_string(c.line) + ": ", 0), 0U) << message;
    EXPECT_NE(message.find(c.reason), std::string::npos) << message;
    EXPECT_EQ(message.find('/'), std::string::npos) << message;
  }
}

std::vector<BrokenCase> broken_cases() {
  return {
      {"empty.mtx", 1, "the file is empty"},
      {"no_header.mtx", 1, "missing header '%%MatrixMarket'"},
      {"bom_header.mtx", 1, "missing header '%%MatrixMarket'"},
      {"header_four_fields.mtx", 1, "the header has 4 fields, expected 5"},
      {"object_vector.mtx", 1, "object 'vector' is not supported"},
      {"format_array.mtx", 1, "format 'array' is not supported"},
      {"field_complex.mtx", 1, "field 'complex' is not supported"},
      {"symmetry_skew.mtx", 1, "symmetry 'skew-symmetric' is not supported"},
      {"symmetry_hermitian.mtx", 1, "symmetry 'hermitian' is not supported"},
      {"no_size_line.mtx", 3, "the file ends before the size line"},
      {"size_two_fields.mtx", 2, "the size line has 2 fields, expected 3"},
      {"size_not_integer.mtx", 2, "rows '3.0' is not an integer"},
      {"size_negative.mtx", 2, "rows -1 is negative"},
      {"size_too_many_rows.mtx", 2, "2147483648 rows; the limit is 2147483647"},
      {"not_square.mtx", 2, "a graph must be square: 3 rows, 4 columns"},
      {"size_rows_for_entries.mtx", 2,
       "2147483647 rows for an entry count of 1; the limit is 1048592 rows (2^20 and 16 for each "
       "entry)"},
      {"entry_field_count.mtx", 3, "the entry has 3 fields, expected 2 for field 'pattern'"},
      {"index_zero.mtx", 3, "row index 0 is out of range 1..3"},
      {"index_too_large.mtx", 4, "column index 4 is out of range 1..3"},
      {"index_fraction.mtx", 3, "row index '1.5' is not an integer"},
      {"value_text.mtx", 3, "value 'abc' is not a decimal number"},
      {"value_nan.mtx", 3, "value 'nan' is not a decimal number"},
      {"value_inf.mtx", 3, "value 'inf' is not a decimal number"},
      {"value_overflow.mtx", 3, "value '1e400' is out of the range of double"},
      {"integer_fraction.mtx", 3, "value '2.5' is not an integer"},
      {"integer_too_large.mtx", 3, "integer value 9007199254740993 has no exact double"},
      {"symmetric_upper.mtx", 3, "entry (1, 2) is above the diagonal"},
      {"too_few_entries.mtx", 5, "the file ends after 2 of 3 entries"},
      {"too_many_entries.mtx", 6, "more entries than the size line states (3)"},
      {"control_byte.mtx", 3, "unexpected byte 0x00"},
      {"weight_zero.mtx", 3, "weight 0 is not an integer from 1 to 1024", ValueCheck::weight},
      {"weight_negative.mtx", 3, "weight -2 is not an integer from 1 to 1024", ValueCheck::weight},
      {"weight_fraction.mtx", 3, "weight 2.5 is not an integer from 1 to 1024", ValueCheck::weight},
      {"weight_too_large.mtx", 3, "weight 1025 is not an integer from 1 to 1024",
       ValueCheck::weight},
  };
}

std::string case_name(const std::string& file) { return file.substr(0, file.find('.')); }

INSTANTIATE_TEST_SUITE_P(Broken, MatrixMarketFiles, ::testing::ValuesIn(broken_cases()),
                         [](const auto& test_case) { return case_name(test_case.param.file); });

TEST(MatrixMarketFilesCount, EachFileHasACase) {
  std::size_t files = 0;
  for (const auto& entry : std::filesystem::directory_iterator(broken_file("").parent_path())) {
    if (entry.path().extension() == ".mtx") {
      ++files;
    }
  }
  EXPECT_EQ(files, broken_cases().size());
}

TEST(MatrixMarketFilesWeights, WeightFilesRefusedOnlyWithWeightCheck) {
  for (const std::string name :
       {"weight_zero.mtx", "weight_negative.mtx", "weight_fraction.mtx", "weight_too_large.mtx"}) {
    SCOPED_TRACE(name);
    const EntryList list = read_file(broken_file(name), ValueCheck::finite);
    EXPECT_EQ(list.values.size(), 1U);
    EXPECT_THROW(static_cast<void>(read_file(broken_file(name), ValueCheck::weight)), InputError);
  }
}

}  // namespace
}  // namespace sagmal
