// The small-case reader of K2 and the cases of one call, with files in memory
// (docs/architecture.md, 15.3.2, 15.3.5, 15.6.2 and 15.6.3). Each refusal of
// the index and of the files of a case has its own test line.

#include "sagmal/kernels/internal/spgemm_small_cases.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/kernels/internal/spgemm_part.hpp"
#include "support/memory_opener.hpp"
#include "support/optional_value.hpp"

namespace sagmal::spgemm {
namespace {

const std::filesystem::path folder = "cases/spgemm";

const std::string index_head = "sagmal-cases 1\npart spgemm\nseed 1\n";

// The input tiny: A is 2 x 3, B is 3 x 2; the random mask has (0, 1) and
// (1, 0).
const std::string tiny_random =
    "tiny/plus-times/random plus-times random tiny/tiny.mtx tiny/tiny-b.mtx tiny/mask-random.txt "
    "tiny/plus-times/random.expected.txt 3\n";
const std::string tiny_none =
    "tiny/plus-pair/none plus-pair none tiny/tiny.mtx tiny/tiny-b.mtx - "
    "tiny/plus-pair/none.expected.txt -\n";
// The input sq: A is 2 x 2, and B is A (the same file).
const std::string sq_a =
    "sq/plus-second/a plus-second a sq/sq.mtx sq/sq.mtx sq/mask-a.txt "
    "sq/plus-second/a.expected.txt 1\n";

void add_files(testing::MemoryOpener& files) {
  files.add_file(folder / "tiny/tiny.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n2 3 3\n1 1 5\n1 3 2\n2 2 7\n");
  files.add_file(folder / "tiny/tiny-b.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 2 1\n2 1 3\n3 2 4\n");
  files.add_file(folder / "tiny/mask-random.txt", "sagmal-matrix 1 pattern 2 2\n0 1\n1 0\n");
  files.add_file(folder / "tiny/plus-times/random.expected.txt",
                 "sagmal-matrix 1 real 2 2\n0 1 13\n1 0 21\n");
  files.add_file(folder / "tiny/plus-pair/none.expected.txt",
                 "sagmal-matrix 1 int 2 2\n0 1 2\n1 0 1\n");
  files.add_file(folder / "sq/sq.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 2 3\n2 2 4\n");
  files.add_file(folder / "sq/mask-a.txt", "sagmal-matrix 1 pattern 2 2\n0 1\n1 1\n");
  files.add_file(folder / "sq/plus-second/a.expected.txt",
                 "sagmal-matrix 1 real 2 2\n0 1 4\n1 1 4\n");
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

// The error of the files of the first case line, after one file is replaced.
std::string error_of_case(const std::string& line, const std::filesystem::path& file = {},
                          const std::string& content = {}) {
  testing::MemoryOpener files;
  add_files(files);
  if (!file.empty()) {
    files.add_file(folder / file, content);
  }
  files.add_file(folder / "cases.txt", index_head + line);
  try {
    const SmallCaseIndex index = read_small_case_index(files, folder);
    static_cast<void>(read_small_case(files, folder, index.cases.at(0)));
  } catch (const Error& error) {
    return error.what();
  }
  return "(no error)";
}

// --- The index (15.6.3) ------------------------------------------------------

TEST(SpgemmSmallCases, ReadsTheIndex) {
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt",
                 index_head + "# a comment\n\n" + tiny_random + tiny_none + sq_a);
  const SmallCaseIndex index = read_small_case_index(files, folder);
  EXPECT_EQ(index.seed, 1U);
  ASSERT_EQ(index.cases.size(), 3U);
  const SmallCaseLine& first = index.cases[0];
  EXPECT_EQ(first.key, "tiny/plus-times/random");
  EXPECT_EQ(first.semiring, "plus-times");
  EXPECT_EQ(first.mask, "random");
  EXPECT_EQ(first.a, std::filesystem::path("tiny/tiny.mtx"));
  EXPECT_EQ(first.b, std::filesystem::path("tiny/tiny-b.mtx"));
  EXPECT_EQ(first.mask_file, std::filesystem::path("tiny/mask-random.txt"));
  EXPECT_EQ(first.expected, std::filesystem::path("tiny/plus-times/random.expected.txt"));
  EXPECT_EQ(first.products, std::optional<offset_t>(3));
  EXPECT_TRUE(index.cases[1].mask_file.empty());
  EXPECT_EQ(index.cases[1].products, std::nullopt);
  EXPECT_EQ(index.cases[2].a, index.cases[2].b);
}

TEST(SpgemmSmallCases, MissingFolderNamesNoPath) {
  const testing::MemoryOpener files;
  try {
    static_cast<void>(read_small_case_index(files, "/some/where/cases/spgemm"));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(std::string(error.what()),
              "cases.txt: the small cases are not in the place of the build; build the runner "
              "again");
  }
}

TEST(SpgemmSmallCases, IndexOfAnotherPart) {
  EXPECT_EQ(error_of_index("sagmal-cases 1\npart spmv\nseed 1\n"),
            "cases.txt:2: expected 'part spgemm'");
}

TEST(SpgemmSmallCases, BrokenCaseLines) {
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none a b - e\n"),
            "cases.txt:4: expected 8 fields '<key> <p_semiring> <p_mask> <a> <b> <mask or -> "
            "<expected> <products or ->', found 7");
  EXPECT_EQ(error_of_index(index_head + "t/min-second/none min-second none a b - e -\n"),
            "cases.txt:4: unknown semiring 'min-second'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/values plus-times values a b m e 1\n"),
            "cases.txt:4: unknown mask 'values'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-pair/none plus-times none a b - e -\n"),
            "cases.txt:4: the key 't/plus-pair/none' is not '<input>/plus-times/none'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/random plus-times none a b - e -\n"),
            "cases.txt:4: the key 't/plus-times/random' is not '<input>/plus-times/none'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none ../a b - e -\n"),
            "cases.txt:4: the a file '../a' is not a relative path with '/' and without '..'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none a /b - e -\n"),
            "cases.txt:4: the b file '/b' is not a relative path with '/' and without '..'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/random plus-times random a b m/../m e 1\n"),
            "cases.txt:4: the mask file 'm/../m' is not a relative path with '/' and without '..'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none a b - e/ -\n"),
            "cases.txt:4: the expected file 'e/' is not a relative path with '/' and without '..'");
  EXPECT_EQ(error_of_index(index_head + tiny_random + tiny_random),
            "cases.txt:5: the key 'tiny/plus-times/random' occurs two times");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none\x01 plus-times none a b - e -\n"),
            "cases.txt:4: unexpected byte 0x01");
}

TEST(SpgemmSmallCases, MaskFieldMustFitTheMask) {
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/random plus-times random a b - e 1\n"),
            "cases.txt:4: the mask 'random' needs a mask file, not '-'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none a b m e -\n"),
            "cases.txt:4: the mask 'none' has no mask file; write '-'");
}

TEST(SpgemmSmallCases, ProductsFieldMustFitTheMask) {
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/none plus-times none a b - e 4\n"),
            "cases.txt:4: the mask 'none' has no products value; write '-'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/ones plus-times ones a b m e -\n"),
            "cases.txt:4: the mask 'ones' needs a products value, not '-'");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/ones plus-times ones a b m e x\n"),
            "cases.txt:4: the products value 'x' is not an integer from 0 to 2^63 - 1");
  EXPECT_EQ(error_of_index(index_head + "t/plus-times/ones plus-times ones a b m e -3\n"),
            "cases.txt:4: the products value '-3' is not an integer from 0 to 2^63 - 1");
}

TEST(SpgemmSmallCases, OneProductsValueForEachInputAndMask) {
  const std::string pair_line =
      "tiny/plus-pair/random plus-pair random tiny/tiny.mtx tiny/tiny-b.mtx tiny/mask-random.txt "
      "tiny/plus-pair/random.expected.txt ";
  EXPECT_EQ(error_of_index(index_head + tiny_random + pair_line + "4\n"),
            "cases.txt:5: the products value 4 differs from 3 of the case "
            "'tiny/plus-times/random' with the same input and mask");
  EXPECT_EQ(error_of_index(index_head + tiny_random + pair_line + "3\n"), "(no error)");
  // Another mask of the same input has its own value.
  EXPECT_EQ(error_of_index(index_head + tiny_random +
                           "tiny/plus-times/ones plus-times ones tiny/tiny.mtx tiny/tiny-b.mtx "
                           "tiny/mask-ones.txt tiny/plus-times/ones.expected.txt 9\n"),
            "(no error)");
}

// --- The files of a case (15.6.2, 15.6.3) ------------------------------------

TEST(SpgemmSmallCases, ReadsTheFilesOfACase) {
  testing::MemoryOpener files;
  add_files(files);
  files.add_file(folder / "cases.txt", index_head + tiny_random + tiny_none + sq_a);
  const SmallCaseIndex index = read_small_case_index(files, folder);

  const SmallCaseData masked = read_small_case(files, folder, index.cases[0]);
  EXPECT_EQ(masked.a.rows(), 2);
  EXPECT_EQ(masked.a.cols(), 3);
  EXPECT_EQ(masked.b.rows(), 3);
  EXPECT_EQ(masked.b.cols(), 2);
  ASSERT_TRUE(masked.mask.has_value());
  const auto& mask = testing::value_of(masked.mask);
  EXPECT_EQ(mask.rows(), 2);
  EXPECT_EQ(mask.cols(), 2);
  EXPECT_EQ(std::vector<index_t>(mask.col_idx().begin(), mask.col_idx().end()),
            (std::vector<index_t>{1, 0}));
  EXPECT_EQ(masked.expected.kind, std::optional<VectorKind>(VectorKind::real));
  EXPECT_EQ(masked.expected.words,
            (std::vector<std::uint64_t>{canonical_bits(13), canonical_bits(21)}));

  const SmallCaseData none = read_small_case(files, folder, index.cases[1]);
  EXPECT_FALSE(none.mask.has_value());
  EXPECT_EQ(none.expected.kind, std::optional<VectorKind>(VectorKind::integer));
  EXPECT_EQ(none.expected.words, (std::vector<std::uint64_t>{2, 1}));

  // B is A: one file for both sides.
  const int opens = files.open_calls();
  const SmallCaseData square = read_small_case(files, folder, index.cases[2]);
  EXPECT_EQ(files.open_calls() - opens, 3);  // A, the mask, the expected file
  EXPECT_EQ(square.b.rows(), square.a.rows());
  EXPECT_EQ(std::vector<index_t>(square.b.col_idx().begin(), square.b.col_idx().end()),
            std::vector<index_t>(square.a.col_idx().begin(), square.a.col_idx().end()));
}

TEST(SpgemmSmallCases, MissingFile) {
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt", index_head + tiny_random);
  const SmallCaseIndex index = read_small_case_index(files, folder);
  EXPECT_THROW(static_cast<void>(read_small_case(files, folder, index.cases[0])), IoError);
}

TEST(SpgemmSmallCases, InnerSizesDoNotFit) {
  EXPECT_EQ(error_of_case(tiny_random, "tiny/tiny-b.mtx",
                          "%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 2 1\n"),
            "tiny/plus-times/random: tiny-b.mtx: B has 2 rows; A has 3 columns, so the product A "
            "times B does not exist");
}

TEST(SpgemmSmallCases, MaskSizeOrKindDoesNotFit) {
  EXPECT_EQ(
      error_of_case(tiny_random, "tiny/mask-random.txt", "sagmal-matrix 1 pattern 2 3\n0 1\n1 0\n"),
      "tiny/plus-times/random: mask-random.txt:1: the size is 2 x 3; the case needs 2 x 2 "
      "(rows of A x columns of B)");
  EXPECT_EQ(error_of_case(tiny_random, "tiny/mask-random.txt",
                          "sagmal-matrix 1 real 2 2\n0 1 1\n1 0 1\n"),
            "tiny/plus-times/random: mask-random.txt:1: the kind is 'real'; a mask file needs "
            "'pattern'");
}

TEST(SpgemmSmallCases, BrokenMaskFile) {
  EXPECT_EQ(
      error_of_case(tiny_random, "tiny/mask-random.txt", "sagmal-matrix 1 pattern 2 2\n1 0\n0 1\n"),
      "tiny/plus-times/random: mask-random.txt:3: entry (0, 1) is not after (1, 0)");
}

TEST(SpgemmSmallCases, ExpectedSizeOrKindDoesNotFit) {
  EXPECT_EQ(error_of_case(tiny_none, "tiny/plus-pair/none.expected.txt",
                          "sagmal-matrix 1 int 3 2\n0 1 2\n1 0 1\n"),
            "tiny/plus-pair/none: none.expected.txt:1: the size is 3 x 2; the case needs 2 x 2 "
            "(rows of A x columns of B)");
  EXPECT_EQ(error_of_case(tiny_none, "tiny/plus-pair/none.expected.txt",
                          "sagmal-matrix 1 real 2 2\n0 1 2\n1 0 1\n"),
            "tiny/plus-pair/none: none.expected.txt:1: the kind is 'real'; the semiring plus-pair "
            "needs 'int'");
  EXPECT_EQ(error_of_case(tiny_none, "tiny/plus-pair/none.expected.txt",
                          "sagmal-matrix 1 pattern 2 2\n0 1\n1 0\n"),
            "tiny/plus-pair/none: none.expected.txt:1: the kind is 'pattern'; the semiring "
            "plus-pair needs 'int'");
}

TEST(SpgemmSmallCases, KeptValueInAnExpectedFile) {
  EXPECT_EQ(error_of_case(tiny_none, "tiny/plus-pair/none.expected.txt",
                          "sagmal-matrix 1 int 2 2\n0 1 2\n1 0 .\n"),
            "tiny/plus-pair/none: none.expected.txt:3: the value '.' is not valid in an expected "
            "file of K2; it is valid only in a result file");
}

TEST(SpgemmSmallCases, MaskedExpectedPositionsAreThoseOfTheMask) {
  const std::filesystem::path expected = "tiny/plus-times/random.expected.txt";
  EXPECT_EQ(error_of_case(tiny_random, expected, "sagmal-matrix 1 real 2 2\n0 1 13\n1 1 21\n"),
            "tiny/plus-times/random: random.expected.txt:3: the entry (1, 1) is not the entry (1, "
            "0) of the mask");
  EXPECT_EQ(error_of_case(tiny_random, expected, "sagmal-matrix 1 real 2 2\n0 0 13\n1 0 21\n"),
            "tiny/plus-times/random: random.expected.txt:2: the entry (0, 0) is not the entry (0, "
            "1) of the mask");
  EXPECT_EQ(error_of_case(tiny_random, expected, "sagmal-matrix 1 real 2 2\n1 0 21\n"),
            "tiny/plus-times/random: random.expected.txt:2: the entry (1, 0) is not the entry (0, "
            "1) of the mask");
  EXPECT_EQ(error_of_case(tiny_random, expected, "sagmal-matrix 1 real 2 2\n0 1 13\n"),
            "tiny/plus-times/random: random.expected.txt:1: the file has 1 entries; the mask has "
            "2");
  EXPECT_EQ(
      error_of_case(tiny_random, expected, "sagmal-matrix 1 real 2 2\n0 1 13\n1 0 21\n1 1 3\n"),
      "tiny/plus-times/random: random.expected.txt:1: the file has 3 entries; the mask has 2");
}

TEST(SpgemmSmallCases, LineWithAnUnknownSemiringOrMask) {
  testing::MemoryOpener files;
  add_files(files);
  SmallCaseLine line;
  line.key = "tiny/min-second/none";
  line.semiring = "min-second";
  line.mask = "none";
  EXPECT_THROW(static_cast<void>(read_small_case(files, folder, line)), InputError);
  line.semiring = "plus-times";
  line.mask = "random";  // a mask without a mask file
  EXPECT_THROW(static_cast<void>(read_small_case(files, folder, line)), InputError);
}

// --- The cases of one call (15.3.2, 15.3.5) ----------------------------------

std::vector<PlannedCase> graph_cases_of(const std::filesystem::path& graph, Mode mode = Mode::all,
                                        std::optional<std::string> case_key = std::nullopt) {
  RunOptions options;
  options.graph = graph;
  options.mode = mode;
  options.case_key = std::move(case_key);
  const testing::MemoryOpener files;
  return spgemm_cases(options, files, "cases");
}

TEST(SpgemmCases, FourCasesOnAGraphInOrder) {
  const auto cases = graph_cases_of("g.mtx");
  ASSERT_EQ(cases.size(), 4U);
  EXPECT_EQ(cases[0].key, "plus-times/a");
  EXPECT_EQ(cases[1].key, "plus-pair/a");
  EXPECT_EQ(cases[2].key, "plus-second/none");
  EXPECT_EQ(cases[3].key, "plus-pair/none");
  EXPECT_FALSE(cases[0].input.has_value());
  ASSERT_EQ(cases[2].params.size(), 3U);
  EXPECT_EQ(cases[2].params[0].text, "plus-second");
  EXPECT_EQ(cases[2].params[1].text, "none");
  EXPECT_EQ(cases[2].params[2].text, "graph");
  EXPECT_EQ(cases[0].forms, Forms::seq_and_kokkos);
  EXPECT_EQ(cases[1].forms, Forms::seq_and_kokkos);
  EXPECT_EQ(cases[2].forms, Forms::seq_only);
  EXPECT_EQ(cases[3].forms, Forms::seq_only);
}

TEST(SpgemmCases, FormsOnTheGroupsOfTheSuite) {
  const auto medium = graph_cases_of("suite/medium/g.csrbin");
  EXPECT_EQ(medium[0].forms, Forms::seq_and_kokkos);
  EXPECT_EQ(medium[1].forms, Forms::seq_and_kokkos);
  const auto large = graph_cases_of("suite/large/g.csrbin");
  ASSERT_EQ(large.size(), 4U);
  EXPECT_EQ(large[0].forms, Forms::kokkos_only);
  EXPECT_EQ(large[1].forms, Forms::kokkos_only);
  EXPECT_EQ(large[2].forms, Forms::seq_only);
  EXPECT_EQ(large[3].forms, Forms::seq_only);
  // The name in the path counts, after the normal form.
  EXPECT_EQ(graph_cases_of("suite/large/../medium/g.csrbin")[0].forms, Forms::seq_and_kokkos);
  EXPECT_EQ(graph_cases_of("suite/Large/g.csrbin")[0].forms, Forms::seq_and_kokkos);
  // A generator has no group: the full plan.
  RunOptions options;
  options.graph = GraphSource(GeneratorSpec{"gnm", {}});
  const testing::MemoryOpener files;
  EXPECT_EQ(spgemm_cases(options, files, "cases")[0].forms, Forms::seq_and_kokkos);
}

TEST(SpgemmCases, OnlyMaskedCasesInTheFormSeqOnALargeGraph) {
  try {
    static_cast<void>(graph_cases_of("suite/large/g.csrbin", Mode::seq, "plus-times"));
    FAIL() << "no error";
  } catch (const UsageError& error) {
    EXPECT_EQ(std::string(error.what()),
              "--case 'plus-times': on a graph of the group large, the sequential form runs only "
              "the cases without a mask (plus-second/none, plus-pair/none)");
  }
  EXPECT_THROW(static_cast<void>(graph_cases_of("suite/large/g.csrbin", Mode::seq, "plus-pair/a")),
               UsageError);
  // Each other combination is valid here; the supervisor treats a form
  // without a selected case (13.8).
  EXPECT_EQ(graph_cases_of("suite/large/g.csrbin", Mode::all, "plus-times").size(), 1U);
  EXPECT_EQ(graph_cases_of("suite/large/g.csrbin", Mode::kokkos, "plus-times").size(), 1U);
  EXPECT_EQ(graph_cases_of("suite/large/g.csrbin", Mode::seq, "plus-pair").size(), 2U);
  EXPECT_EQ(graph_cases_of("suite/large/g.csrbin", Mode::seq).size(), 4U);
  EXPECT_EQ(graph_cases_of("suite/medium/g.csrbin", Mode::seq, "plus-times").size(), 1U);
  EXPECT_EQ(graph_cases_of("suite/large/g.csrbin", Mode::kokkos, "plus-second").size(), 1U);
}

TEST(SpgemmCases, CaseSelectsByPrefix) {
  const auto pair = graph_cases_of("g.mtx", Mode::all, "plus-pair");
  ASSERT_EQ(pair.size(), 2U);
  EXPECT_EQ(pair[0].key, "plus-pair/a");
  EXPECT_EQ(pair[1].key, "plus-pair/none");
  EXPECT_THROW(static_cast<void>(graph_cases_of("g.mtx", Mode::all, "plus")), UsageError);
}

TEST(SpgemmCases, SmallCasesFromTheIndex) {
  RunOptions options;
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt", index_head + tiny_random + tiny_none + sq_a);
  const auto cases = spgemm_cases(options, files, "cases");
  ASSERT_EQ(cases.size(), 3U);
  EXPECT_EQ(cases[0].key, "tiny/plus-times/random");
  EXPECT_EQ(cases[0].forms, Forms::seq_and_kokkos);
  EXPECT_EQ(cases[1].forms, Forms::seq_only);
  EXPECT_EQ(cases[2].forms, Forms::seq_and_kokkos);
  ASSERT_TRUE(cases[1].input.has_value());
  const auto& input = testing::value_of(cases[1].input);
  EXPECT_EQ(input.name, "tiny.mtx");
  EXPECT_EQ(input.source, SourceKind::file);
  EXPECT_EQ(input.hash, 0U);
  EXPECT_EQ(cases[1].params[0].text, "plus-pair");
  EXPECT_EQ(cases[1].params[1].text, "none");
  EXPECT_EQ(cases[1].params[2].text, "small");
  options.case_key = "tiny";
  EXPECT_EQ(spgemm_cases(options, files, "cases").size(), 2U);
  options.case_key = "sq/plus-second/a";
  EXPECT_EQ(spgemm_cases(options, files, "cases").size(), 1U);
}

TEST(SpgemmCases, PartInfo) {
  const PartInfo& part = part_info();
  EXPECT_EQ(part.name, "spgemm");
  EXPECT_TRUE(part.small_cases);
  ASSERT_EQ(part.columns.size(), 6U);
  EXPECT_EQ(part.columns[0], "p_semiring");
  EXPECT_EQ(part.columns[1], "p_mask");
  EXPECT_EQ(part.columns[2], "p_input");
  EXPECT_EQ(part.columns[3], "q_products");
  EXPECT_EQ(part.columns[4], "q_result_entries");
  EXPECT_EQ(part.columns[5], "extra");
  EXPECT_EQ(part.cases, &spgemm_cases);
  EXPECT_EQ(&part_info(), &part);
  EXPECT_EQ(graph_case_key("plus-pair", "a"), "plus-pair/a");
}

}  // namespace
}  // namespace sagmal::spgemm
