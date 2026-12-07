// The reader of the small K1 cases (docs/architecture.md, 13.21 and 13.22),
// with files in memory.

#include "sagmal/kernels/internal/small_cases.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/kernels/internal/spmv_part.hpp"
#include "support/memory_opener.hpp"
#include "support/optional_value.hpp"

namespace sagmal::spmv {
namespace {

const std::filesystem::path folder = "cases/spmv";

const std::string index_head = "sagmal-cases 1\npart spmv\nseed 1\n";
const std::string tiny_line =
    "tiny/plus-times/random plus-times random tiny/tiny.mtx tiny/plus-times/x.txt "
    "tiny/mask-random.txt tiny/plus-times/random.expected.txt\n";
const std::string tiny_none_line =
    "tiny/min-second/none min-second none tiny/tiny.mtx tiny/min-second/x.txt - "
    "tiny/min-second/none.expected.txt\n";

// A 2 x 3 matrix with two entries.
void add_tiny(testing::MemoryOpener& files) {
  files.add_file(folder / "tiny/tiny.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n2 3 2\n1 1 5\n2 3 7\n");
  files.add_file(folder / "tiny/plus-times/x.txt", "sagmal-vector 1 real 3\n0 1\n1 -2\n2 3\n");
  files.add_file(folder / "tiny/mask-random.txt", "sagmal-vector 1 mask 2\n0 1\n1 0\n");
  files.add_file(folder / "tiny/plus-times/random.expected.txt",
                 "sagmal-vector 1 real 2\n0 5\n1 .\n");
  files.add_file(folder / "tiny/min-second/x.txt", "sagmal-vector 1 int 3\n0 -4\n1 8\n2 1\n");
  files.add_file(folder / "tiny/min-second/none.expected.txt",
                 "sagmal-vector 1 int 2\n0 -4\n1 1\n");
}

std::string error_of_index(const std::string& text) {
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt", text);
  try {
    static_cast<void>(read_small_case_index(files, folder));
  } catch (const InputError& error) {
    return error.what();
  }
  return "(no error)";
}

TEST(KernelsSmallCases, ReadsTheIndex) {
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt", index_head + "# a comment\n\n" + tiny_line + tiny_none_line);
  const SmallCaseIndex index = read_small_case_index(files, folder);
  EXPECT_EQ(index.seed, 1U);
  ASSERT_EQ(index.cases.size(), 2U);
  EXPECT_EQ(index.cases[0].key, "tiny/plus-times/random");
  EXPECT_EQ(index.cases[0].semiring, "plus-times");
  EXPECT_EQ(index.cases[0].mask, "random");
  EXPECT_EQ(index.cases[0].matrix, std::filesystem::path("tiny/tiny.mtx"));
  EXPECT_EQ(index.cases[0].mask_file, std::filesystem::path("tiny/mask-random.txt"));
  EXPECT_TRUE(index.cases[1].mask_file.empty());
}

TEST(KernelsSmallCases, MissingFolderNamesNoPath) {
  const testing::MemoryOpener files;
  try {
    static_cast<void>(read_small_case_index(files, "/some/where/cases/spmv"));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(std::string(error.what()),
              "cases.txt: the small cases are not in the place of the build; build the runner "
              "again");
  }
}

TEST(KernelsSmallCases, BrokenHeaderLines) {
  EXPECT_EQ(error_of_index(""), "cases.txt:1: the file is empty");
  EXPECT_EQ(error_of_index("sagmal-cases 2\npart spmv\nseed 1\n"),
            "cases.txt:1: expected 'sagmal-cases 1'");
  EXPECT_EQ(error_of_index("sagmal-cases 1\npart spgemm\nseed 1\n"),
            "cases.txt:2: expected 'part spmv'");
  EXPECT_EQ(error_of_index("sagmal-cases 1\npart spmv\n"),
            "cases.txt:3: the line 'seed ...' is missing");
  EXPECT_EQ(error_of_index("sagmal-cases 1\npart spmv\nseed -1\n"),
            "cases.txt:3: the seed is not an integer from 0 to 2^64 - 1");
}

TEST(KernelsSmallCases, BrokenCaseLines) {
  EXPECT_EQ(error_of_index(index_head + "a b c\n"),
            "cases.txt:4: expected 7 fields '<key> <p_semiring> <p_mask> <matrix> <x> <mask or -> "
            "<expected>', found 3");
  EXPECT_EQ(error_of_index(index_head + "t/plus-pair/none plus-pair none m x - e\n"),
            "cases.txt:4: unknown semiring 'plus-pair'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/half plus-times half m x - e\n"),
            "cases.txt:4: unknown mask 'half'");
  EXPECT_EQ(error_of_index(index_head + "t/min-second/none plus-times none m x - e\n"),
            "cases.txt:4: the key 't/min-second/none' is not '<input>/plus-times/none'");
  EXPECT_EQ(error_of_index(index_head + "plus-times/none plus-times none m x - e\n"),
            "cases.txt:4: the key 'plus-times/none' is not '<input>/plus-times/none'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none ../m x - e\n"),
            "cases.txt:4: the matrix file '../m' is not a relative path with '/' and without '..'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none /m x - e\n"),
            "cases.txt:4: the matrix file '/m' is not a relative path with '/' and without '..'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/random plus-times random m x - e\n"),
            "cases.txt:4: the mask 'random' needs a mask file, not '-'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none m x k e\n"),
            "cases.txt:4: the mask 'none' has no mask file; write '-'");
  EXPECT_EQ(error_of_index(index_head + tiny_line + tiny_line),
            "cases.txt:5: the key 'tiny/plus-times/random' occurs two times");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none\x01 plus-times none m x - e\n"),
            "cases.txt:4: unexpected byte 0x01");
}

TEST(KernelsSmallCases, ReadsTheFilesOfACase) {
  testing::MemoryOpener files;
  add_tiny(files);
  files.add_file(folder / "cases.txt", index_head + tiny_line + tiny_none_line);
  const SmallCaseIndex index = read_small_case_index(files, folder);
  const SmallCaseData data = read_small_case(files, folder, index.cases[0]);
  EXPECT_EQ(data.matrix.rows(), 2);
  EXPECT_EQ(data.matrix.cols(), 3);
  EXPECT_EQ(data.x,
            (std::vector<std::uint64_t>{canonical_bits(1), canonical_bits(-2), canonical_bits(3)}));
  EXPECT_EQ(data.mask, (std::vector<mask_t>{1, 0}));
  EXPECT_EQ(data.expected, (std::vector<std::uint64_t>{canonical_bits(5), 0}));

  const SmallCaseData none = read_small_case(files, folder, index.cases[1]);
  EXPECT_TRUE(none.mask.empty());
  EXPECT_EQ(none.expected[0], static_cast<std::uint64_t>(std::int64_t{-4}));
}

std::string error_of_case(testing::MemoryOpener& files, const std::string& line) {
  files.add_file(folder / "cases.txt", index_head + line);
  try {
    const SmallCaseIndex index = read_small_case_index(files, folder);
    static_cast<void>(read_small_case(files, folder, index.cases.at(0)));
  } catch (const Error& error) {
    return error.what();
  }
  return "(no error)";
}

TEST(KernelsSmallCases, MissingFile) {
  testing::MemoryOpener files;
  add_tiny(files);
  files.add_file(folder / "cases.txt", index_head + tiny_line);
  const SmallCaseIndex index = read_small_case_index(files, folder);
  testing::MemoryOpener without_x;
  without_x.add_file(folder / "tiny/tiny.mtx",
                     "%%MatrixMarket matrix coordinate integer general\n2 3 0\n");
  EXPECT_THROW(static_cast<void>(read_small_case(without_x, folder, index.cases[0])), IoError);
}

TEST(KernelsSmallCases, KindOrLengthThatDoesNotFit) {
  testing::MemoryOpener files;
  add_tiny(files);
  files.add_file(folder / "tiny/plus-times/x.txt", "sagmal-vector 1 int 3\n0 1\n1 -2\n2 3\n");
  EXPECT_EQ(error_of_case(files, tiny_line),
            "tiny/plus-times/random: x.txt:1: the kind is 'int'; the semiring plus-times needs "
            "'real'");
  files.add_file(folder / "tiny/plus-times/x.txt", "sagmal-vector 1 real 2\n0 1\n1 -2\n");
  EXPECT_EQ(error_of_case(files, tiny_line),
            "tiny/plus-times/random: x.txt:1: the length is 2; the matrix needs 3");
}

TEST(KernelsSmallCases, IndexValueOutsideIndexT) {
  testing::MemoryOpener files;
  add_tiny(files);
  files.add_file(folder / "tiny/min-second/x.txt",
                 "sagmal-vector 1 int 3\n0 -4\n1 2147483648\n2 1\n");
  EXPECT_EQ(error_of_case(files, tiny_none_line),
            "tiny/min-second/none: x.txt:3: the value 2147483648 is outside the range of index_t");
}

TEST(KernelsSmallCases, DotRowsMustBeTheMaskZeroRows) {
  testing::MemoryOpener files;
  add_tiny(files);
  files.add_file(folder / "tiny/plus-times/random.expected.txt",
                 "sagmal-vector 1 real 2\n0 5\n1 6\n");
  EXPECT_EQ(error_of_case(files, tiny_line),
            "tiny/plus-times/random: random.expected.txt:3: row 1 has mask 0 and needs '.'");
  files.add_file(folder / "tiny/plus-times/random.expected.txt",
                 "sagmal-vector 1 real 2\n0 .\n1 .\n");
  EXPECT_EQ(error_of_case(files, tiny_line),
            "tiny/plus-times/random: random.expected.txt:2: row 0 is checked and cannot be '.'");
}

// --- The cases of one call (13.16, 13.22) -----------------------------------------

TEST(KernelsCases, TenCasesOnAGraphInOrder) {
  RunOptions options;
  options.graph = std::filesystem::path("g.mtx");
  const testing::MemoryOpener files;
  const auto cases = spmv_cases(options, files, "cases");
  ASSERT_EQ(cases.size(), 10U);
  EXPECT_EQ(cases[0].key, "plus-times/none");
  EXPECT_EQ(cases[1].key, "plus-times/random");
  EXPECT_EQ(cases[4].key, "min-second/none");
  EXPECT_EQ(cases[9].key, "max-weight-index/random");
  EXPECT_FALSE(cases[0].input.has_value());
  ASSERT_EQ(cases[9].params.size(), 3U);
  EXPECT_EQ(cases[9].params[0].text, "max-weight-index");
  EXPECT_EQ(cases[9].params[1].text, "random");
  EXPECT_EQ(cases[9].params[2].text, "graph");
}

TEST(KernelsCases, CaseSelectsByPrefix) {
  RunOptions options;
  options.graph = std::filesystem::path("g.mtx");
  options.case_key = "plus-times";
  const testing::MemoryOpener files;
  const auto cases = spmv_cases(options, files, "cases");
  ASSERT_EQ(cases.size(), 2U);
  options.case_key = "plus";
  EXPECT_THROW(static_cast<void>(spmv_cases(options, files, "cases")), UsageError);
}

TEST(KernelsCases, SmallCasesFromTheIndex) {
  RunOptions options;
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt", index_head + tiny_line + tiny_none_line);
  const auto cases = spmv_cases(options, files, "cases");
  ASSERT_EQ(cases.size(), 2U);
  EXPECT_EQ(cases[1].key, "tiny/min-second/none");
  ASSERT_TRUE(cases[1].input.has_value());
  const auto& input = testing::value_of(cases[1].input);
  EXPECT_EQ(input.name, "tiny.mtx");
  EXPECT_EQ(input.source, SourceKind::file);
  EXPECT_EQ(input.hash, 0U);
  EXPECT_EQ(cases[1].params[2].text, "small");
  options.case_key = "tiny/min-second";
  EXPECT_EQ(spmv_cases(options, files, "cases").size(), 1U);
}

TEST(KernelsCases, PartInfo) {
  const PartInfo& part = part_info();
  EXPECT_EQ(part.name, "spmv");
  EXPECT_TRUE(part.small_cases);
  ASSERT_EQ(part.columns.size(), 4U);
  EXPECT_EQ(part.columns[0], "p_semiring");
  EXPECT_EQ(part.columns[3], "extra");
  EXPECT_EQ(&part_info(), &part);
}

}  // namespace
}  // namespace sagmal::spmv
