// Tests of the reference data reader with real files (docs/architecture.md,
// 12.2).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/types.hpp"
#include "support/temp_dir.hpp"
#include "support/test_data.hpp"

namespace sagmal {
namespace {

constexpr std::uint64_t broken_hash = 0x0123456789abcdefULL;

// The hash of the triangle of tests/data/graphs/triangle.mtx:
// the stored lower triangle (2,1), (3,1), (3,2), mirrored.
std::uint64_t triangle_hash() {
  const CsrMatrix<pattern_t> triangle(3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1});
  return graph_hash(triangle, {});
}

std::filesystem::path graphs_dir() { return testing::test_data_dir() / "graphs"; }

// The example file of the format. Its values are invented, so it is not next
// to triangle.mtx: the runner would read it as the data of that graph
// (docs/architecture.md, 12.2 and 13.16).
std::filesystem::path example_file() {
  return testing::test_data_dir() / "reference" / "example.ref";
}

TEST(ReferenceFiles, FileNextToGraphHasTheGraphStem) {
  EXPECT_EQ(reference_path_for(graphs_dir() / "triangle.mtx"), graphs_dir() / "triangle.ref");
  EXPECT_EQ(reference_path_for(graphs_dir() / "g.csrbin").filename(), "g.ref");
}

TEST(ReferenceFiles, ReadsExampleFile) {
  ASSERT_EQ(triangle_hash(), 0x1ffd722f18ffb733ULL);
  const FileSystemOpener opener;
  const FileReferenceDataReader reader(opener);
  const auto data = reader.read_if_exists(example_file(), triangle_hash());
  if (!data.has_value()) {
    FAIL() << "example.ref is missing";
  }
  EXPECT_EQ(data->seed(), 1U);
  EXPECT_EQ(data->size(), 3U);
  EXPECT_EQ(data->integer("triangles", "count"), 1);
  EXPECT_EQ(data->real("rsb", "lambda"), 3.0);
  EXPECT_EQ(data->fingerprint("spmv", "plus-times/none").entries, 6);
  // The graph file next to the reference data gives the same hash.
  std::ifstream graph(graphs_dir() / "triangle.mtx", std::ios::binary);
  const NormalizeResult base =
      normalize(read_matrix_market(graph, "triangle.mtx", ValueCheck::finite));
  EXPECT_EQ(graph_hash(base.form.structure, base.form.values), triangle_hash());
}

TEST(ReferenceFiles, ExplicitPathOverrides) {
  const testing::TempDir dir;
  const auto other = dir.write_file(
      "chosen.ref", "sagmal-reference 1\ngraph_hash 1ffd722f18ffb733\nseed 9\nx y int 5\n");
  const FileSystemOpener opener;
  const FileReferenceDataReader reader(opener);
  const ReferenceData data = reader.read(other, triangle_hash());
  EXPECT_EQ(data.seed(), 9U);
  EXPECT_EQ(data.integer("x", "y"), 5);
  EXPECT_FALSE(data.contains("triangles", "count"));
}

TEST(ReferenceFiles, AbsentGivesNoValue) {
  const testing::TempDir dir;
  const FileSystemOpener opener;
  const FileReferenceDataReader reader(opener);
  EXPECT_FALSE(reader.read_if_exists(reference_path_for(dir.path() / "g.mtx"), 1).has_value());
}

TEST(ReferenceFiles, ExplicitAbsentIsIoError) {
  const testing::TempDir dir;
  const FileSystemOpener opener;
  const FileReferenceDataReader reader(opener);
  try {
    static_cast<void>(reader.read(dir.path() / "absent.ref", 1));
    FAIL() << "no error";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "absent.ref: the file does not exist");
  }
}

struct BrokenCase {
  std::string file;
  std::uint64_t line = 0;
  std::string reason;
  std::uint64_t expected = broken_hash;
};

class ReferenceFilesBroken : public ::testing::TestWithParam<BrokenCase> {};

TEST_P(ReferenceFilesBroken, BrokenFiles) {
  const BrokenCase& c = GetParam();
  const FileSystemOpener opener;
  const FileReferenceDataReader reader(opener);
  try {
    static_cast<void>(
        reader.read(testing::test_data_dir() / "broken" / "ref" / c.file, c.expected));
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
      {"empty.ref", 1, "the file is empty"},
      {"wrong_first_line.ref", 1, "the first line must be 'sagmal-reference 1'"},
      {"version_2.ref", 1, "format version 2 is not supported"},
      {"missing_hash_line.ref", 2, "'graph_hash <16 hex digits>' is expected"},
      {"hash_15_digits.ref", 2, "must have 16 lower-case hex digits"},
      {"hash_upper_case.ref", 2, "must have 16 lower-case hex digits"},
      {"hash_mismatch.ref", 2, "the file belongs to another graph", 0x1ffd722f18ffb733ULL},
      {"missing_seed_line.ref", 3, "'seed <unsigned integer>' is expected"},
      {"seed_negative.ref", 3, "seed '-1' is not an unsigned 64-bit integer"},
      {"record_too_few_fields.ref", 4, "a record needs part, key, kind and value"},
      {"bad_part.ref", 4, "part name 'SpMV' is not valid"},
      {"bad_key.ref", 4, "key 'a!b' is not valid"},
      {"unknown_kind.ref", 4, "kind 'vector' is not known"},
      {"int_extra_field.ref", 4, "kind 'int' needs 1 value; found 2"},
      {"int_fraction.ref", 4, "value '1.5' is not an integer"},
      {"int_overflow.ref", 4, "out of the int64 range"},
      {"real_nan.ref", 4, "value 'nan' is not a decimal number"},
      {"real_overflow.ref", 4, "out of the range of double"},
      {"fingerprint_63.ref", 4, "found 63 hashes"},
      {"fingerprint_65.ref", 4, "found 65 hashes"},
      {"fingerprint_bad_hex.ref", 4,
       "block hash '0123456789abcdeg' must have 16 lower-case hex digits"},
      {"fingerprint_negative_entries.ref", 4, "number of entries '-1' is not an unsigned integer"},
      {"duplicate_record.ref", 5, "record 'spmv a' is already on line 4"},
      {"control_byte.ref", 4, "unexpected byte 0x07"},
  };
}

INSTANTIATE_TEST_SUITE_P(ReferenceFiles, ReferenceFilesBroken, ::testing::ValuesIn(broken_cases()),
                         [](const auto& test_case) {
                           const std::string& file = test_case.param.file;
                           return file.substr(0, file.find('.'));
                         });

TEST(ReferenceFilesCount, EachBrokenFileHasACase) {
  std::size_t files = 0;
  for (const auto& entry :
       std::filesystem::directory_iterator(testing::test_data_dir() / "broken" / "ref")) {
    if (entry.path().extension() == ".ref") {
      ++files;
    }
  }
  EXPECT_EQ(files, broken_cases().size());
}

}  // namespace
}  // namespace sagmal
