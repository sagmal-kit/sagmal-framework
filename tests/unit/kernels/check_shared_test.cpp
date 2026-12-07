// The parts of the check and of the small-case index that K1 and K2 share
// (docs/architecture.md, 13.18, 13.21 and 15.1.3). The K1 tests of the same
// code stay in spmv_check_test.cpp and small_cases_test.cpp; this program
// tests the code with a part other than "spmv".

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/kernels/internal/case_index.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"
#include "sagmal/kernels/internal/spmv_check.hpp"
#include "support/memory_opener.hpp"

namespace sagmal::kernels {
namespace {

std::string skip_reason(const Expected& e) {
  return e.kind == Expected::Kind::skip ? e.skip_reason : std::string("(no skip)");
}

ReferenceData parsed(const std::string& text) {
  std::istringstream in(text);
  return parse_reference_data(in, "g.ref", 0x1234);
}

// --- resolve_graph_expected with the part spgemm ------------------------------

TEST(KernelsShared, ResolveForAnotherPart) {
  ReferenceData data(0x1234, 1);
  data.add_integer("spgemm", "input-rule", 1);
  Fingerprint fp;
  fp.entries = 9;
  data.add_fingerprint("spgemm", "plus-pair/a", fp);

  const Expected masked = resolve_graph_expected(&data, "spgemm", 1, "plus-pair/a", 1, 9);
  ASSERT_EQ(masked.kind, Expected::Kind::fingerprint);
  EXPECT_EQ(masked.fingerprint.entries, 9);
  // Without a checked count (a result without a mask), any count fits.
  EXPECT_EQ(resolve_graph_expected(&data, "spgemm", 1, "plus-pair/a", 1, std::nullopt).kind,
            Expected::Kind::fingerprint);
  EXPECT_EQ(skip_reason(resolve_graph_expected(&data, "spgemm", 1, "plus-pair/a", 1, 8)),
            reference_does_not_fit);
  EXPECT_EQ(skip_reason(resolve_graph_expected(&data, "spgemm", 1, "plus-times/a", 1, 9)),
            "the reference data has no record 'spgemm plus-times/a'");
  // The record of the part spmv does not count for spgemm.
  EXPECT_EQ(skip_reason(resolve_graph_expected(&data, "spmv", 1, "plus-pair/a", 1, 9)),
            reference_does_not_fit);
}

// A file with "spgemm input-rule int 2" gives the skip for K2, while K1 on
// the same file stays ok (architecture 15.3.4). The data goes through the
// writer and the reader of the .ref file.
TEST(KernelsShared, InputRuleOfEachPart) {
  ReferenceData data(0x1234, 1);
  data.add_integer("spgemm", "input-rule", 2);
  data.add_integer("spmv", "input-rule", 1);
  Fingerprint fp;
  fp.entries = 4;
  data.add_fingerprint("spgemm", "plus-pair/a", fp);
  data.add_fingerprint("spmv", "plus-times/random", fp);
  std::ostringstream out;
  write_reference_data(out, data, "g.ref");
  EXPECT_NE(out.str().find("spgemm input-rule int 2\n"), std::string::npos);
  const ReferenceData file = parsed(out.str());

  EXPECT_EQ(skip_reason(resolve_graph_expected(&file, "spgemm", 1, "plus-pair/a", 1, 4)),
            reference_does_not_fit);
  EXPECT_EQ(spmv::resolve_graph_expected(&file, "plus-times/random", 1, 4).kind,
            Expected::Kind::fingerprint);
}

TEST(KernelsShared, NoFileAndOtherSeed) {
  EXPECT_EQ(skip_reason(resolve_graph_expected(nullptr, "spgemm", 1, "plus-pair/a", 1, 3)),
            no_reference_data);
  const ReferenceData data(0x1234, 5);
  EXPECT_EQ(skip_reason(resolve_graph_expected(&data, "spgemm", 1, "plus-pair/a", 1, 3)),
            "the reference data is for seed 5; this run uses seed 1; use --reference");
}

// --- The texts of the check ---------------------------------------------------

TEST(KernelsShared, Texts) {
  const Verdict v = wrong_result("x");
  EXPECT_EQ(v.status, Status::fail);
  EXPECT_EQ(v.failure, Failure::wrong_result);
  EXPECT_EQ(v.message, "x");
  EXPECT_EQ(timer_message(0),
            "timer line: 0 kernel calls; the first line of each kernel function must be the timer "
            "line");
  EXPECT_EQ(timer_message(1),
            "timer line: 1 kernel call; each kernel function must have exactly one timer line, as "
            "its first line");
  const std::vector<std::uint64_t> pair{static_cast<std::uint64_t>(std::int64_t{4}),
                                        static_cast<std::uint64_t>(std::int64_t{-2})};
  EXPECT_EQ(value_text(ValueKind::int_int, pair), "(4, -2)");
  EXPECT_EQ(value_text(ValueKind::integer, pair), "4");
  const std::vector<std::uint64_t> real{canonical_bits(-1.5), 3};
  EXPECT_EQ(value_text(ValueKind::real, real), "-1.5");
  EXPECT_EQ(value_text(ValueKind::real_int, real), "(-1.5, 3)");
  EXPECT_EQ(vector_kind_of(ValueKind::integer), VectorKind::integer);
  EXPECT_EQ(block_rows_text(128, 1), "rows 2 to 3");
  EXPECT_EQ(block_rows_text(3, 0), "no rows");
}

TEST(KernelsShared, FirstDifferentBlock) {
  const Fingerprint a;
  Fingerprint b;
  EXPECT_EQ(first_different_block(a, b), std::nullopt);
  b.entries = 7;  // the counts are not compared
  EXPECT_EQ(first_different_block(a, b), std::nullopt);
  b.blocks.at(5) = 1;
  b.blocks.at(9) = 1;
  EXPECT_EQ(first_different_block(a, b), std::optional<std::size_t>(5));
}

// --- The index of the small cases for a part ---------------------------------

const std::filesystem::path folder = "cases/spgemm";

std::string error_of_index(const std::string& text) {
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt", text);
  try {
    const CaseIndexReader reader(files, folder, "spgemm");
  } catch (const InputError& error) {
    return error.what();
  }
  return "(no error)";
}

TEST(KernelsShared, IndexHeadForAPart) {
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt",
                 "sagmal-cases 1\npart spgemm\nseed 42\n# a comment\n\na b c\nd e\n");
  CaseIndexReader reader(files, folder, "spgemm");
  EXPECT_EQ(reader.seed(), 42U);
  ASSERT_TRUE(reader.next_case());
  EXPECT_EQ(reader.fields().size(), 3U);
  reader.add_key("a");
  ASSERT_TRUE(reader.next_case());
  EXPECT_EQ(reader.fields().size(), 2U);
  try {
    reader.add_key("a");
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(std::string(error.what()), "cases.txt:7: the key 'a' occurs two times");
  }
  EXPECT_FALSE(reader.next_case());

  EXPECT_EQ(error_of_index(""), "cases.txt:1: the file is empty");
  EXPECT_EQ(error_of_index("sagmal-cases 1\npart spmv\nseed 1\n"),
            "cases.txt:2: expected 'part spgemm'");
  EXPECT_EQ(error_of_index("sagmal-cases 1\npart spgemm\n"),
            "cases.txt:3: the line 'seed ...' is missing");
  EXPECT_EQ(error_of_index("sagmal-cases 1\npart spgemm\nseed 1\n"), "(no error)");
}

TEST(KernelsShared, IndexMissingNamesNoPath) {
  const testing::MemoryOpener files;
  try {
    const CaseIndexReader reader(files, "/some/where/cases/spgemm", "spgemm");
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(std::string(error.what()), "cases.txt: " + std::string(missing_cases_message));
  }
}

TEST(KernelsShared, KeysAndPathsOfACaseLine) {
  testing::MemoryOpener files;
  files.add_file(folder / "cases.txt", "sagmal-cases 1\npart spgemm\nseed 1\nx\n");
  CaseIndexReader reader(files, folder, "spgemm");
  ASSERT_TRUE(reader.next_case());
  reader.check_key("tiny/plus-pair/a", "plus-pair", "a");
  EXPECT_THROW(reader.check_key("tiny/plus-pair/a", "plus-pair", "none"), InputError);
  EXPECT_THROW(reader.check_key("plus-pair/a", "plus-pair", "a"), InputError);
  EXPECT_EQ(reader.case_path("tiny/a.mtx", "A"), std::filesystem::path("tiny/a.mtx"));
  try {
    static_cast<void>(reader.case_path("../a.mtx", "A"));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(std::string(error.what()),
              "cases.txt:4: the A file '../a.mtx' is not a relative path with '/' and without "
              "'..'");
  }
  EXPECT_TRUE(valid_case_path("a/b.txt"));
  EXPECT_FALSE(valid_case_path("a//b.txt"));
  EXPECT_FALSE(valid_case_path("a/./b.txt"));
  EXPECT_FALSE(valid_case_path("a\\b.txt"));
  EXPECT_FALSE(valid_case_path("a/"));
  EXPECT_EQ(case_source("t/plus-pair/a", "cases/spgemm/t/a.mtx"), "t/plus-pair/a: a.mtx");
}

}  // namespace
}  // namespace sagmal::kernels
