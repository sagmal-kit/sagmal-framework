// The check of one K2 run (docs/architecture.md, 15.3.3, 15.3.6 and 15.4).
// Each negative test violates exactly one property, and the message names it
// (rules/layer-2/sagmal-framework.md, part 1). No test calculates a product:
// all expected values are fixed. The golden fingerprints come from a Python
// model of 13.19.

#include "sagmal/kernels/internal/spgemm_check.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"
#include "support/seeds.hpp"

namespace sagmal::spgemm {
namespace {

using kernels::CaseLabel;
using kernels::Expected;

const TestSemiringInfo& semiring(std::string_view key) { return *find_test_semiring(key); }

std::uint64_t real(double v) { return canonical_bits(v); }
std::uint64_t integer(std::int64_t v) { return static_cast<std::uint64_t>(v); }

const std::uint64_t half = real(0.5);  // the sentinel of the double semirings (15.2.5)
const std::uint64_t int_min = integer(std::numeric_limits<std::int64_t>::min());

void expect_fail(const Verdict& v, const std::string& message) {
  EXPECT_EQ(v.status, Status::fail);
  EXPECT_EQ(v.failure, Failure::wrong_result);
  EXPECT_EQ(v.message, message);
}

void expect_ok(const Verdict& v) {
  EXPECT_EQ(v.status, Status::ok) << v.message;
  EXPECT_EQ(v.failure, Failure::none);
  EXPECT_TRUE(v.message.empty());
}

void expect_skip(const Verdict& v, std::string_view reason) {
  EXPECT_EQ(v.status, Status::skip);
  EXPECT_EQ(v.failure, Failure::none);
  EXPECT_EQ(v.message, reason);
}

std::vector<std::uint64_t> reals(const std::vector<double>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double v : values) {
    words.push_back(real(v));
  }
  return words;
}

Expected full_of(const CsrWords& w) { return Expected{w.row_ptr, w.col_idx, w.words}; }

// The fingerprint through the list function of 13.19, not through the
// functions under test.
Fingerprint list_fingerprint(const CsrWords& sorted) {
  std::vector<FingerprintEntry> entries;
  for (index_t i = 0; i < sorted.rows; ++i) {
    for (auto k = static_cast<std::size_t>(sorted.row_ptr[static_cast<std::size_t>(i)]);
         k < static_cast<std::size_t>(sorted.row_ptr[static_cast<std::size_t>(i) + 1]); ++k) {
      entries.push_back(FingerprintEntry{
          i, sorted.col_idx[k], std::span<const std::uint64_t>(sorted.words).subspan(k, 1)});
    }
  }
  return fingerprint(sorted.rows, entries);
}

// --- The small case rect without a mask: 4 x 5, plus-times ------------------
//
//   row 0: (0, 1) 3, (0, 4) 5
//   row 1: (1, 0) 2, (1, 2) 17, (1, 3) 4
//   row 2: no entry
//   row 3: (3, 4) 1

CsrWords rect_expected() {
  return {4, 5, {0, 2, 5, 5, 6}, {1, 4, 0, 2, 3, 4}, reals({3, 5, 2, 17, 4, 1})};
}

// The same result with rows 0 and 1 in another order.
CsrWords rect_unsorted() {
  return {4, 5, {0, 2, 5, 5, 6}, {4, 1, 3, 0, 2, 4}, reals({5, 3, 4, 2, 17, 1})};
}

const CaseLabel rect_none{"rect/plus-times/none", 1, true};

Verdict check_rect(CsrWords result, std::int64_t calls = 1, Structure* structure = nullptr) {
  UnmaskedRun run{4, 5, &result, calls};
  Verdict v = check_unmasked(semiring("plus-times"), run, full_of(rect_expected()), rect_none);
  if (structure != nullptr) {
    *structure = run.structure;
  }
  return v;
}

// --- The small case rect with the random mask of seed 1 (15.6.1) ----------

CsrMatrix<pattern_t> rect_mask() {
  return {4, 5, {0, 2, 5, 8, 10}, {1, 4, 2, 3, 4, 1, 2, 4, 1, 4}};
}

const std::vector<std::uint64_t> rect_masked_expected = reals({3, 5, 17, 4, 12, 0, 0, 7, 0, 1});
const CaseLabel rect_random{"rect/plus-times/random", 1, true};

Verdict check_rect_masked(const std::vector<std::uint64_t>& words, std::int64_t calls = 1) {
  const CsrMatrix<pattern_t> mask = rect_mask();
  return check_masked(semiring("plus-times"), MaskedRun{mask.view(), words, calls},
                      Expected{rect_masked_expected}, rect_random);
}

// --- The triangle of 12.6 with the mask A (15.3.3) --------------------------

CsrMatrix<pattern_t> triangle() { return {3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1}}; }

// The words of {5, -0.0, 12, 1, 2, 3}: the canonical word of -0.0 is 0.
const std::vector<std::uint64_t> triangle_words = reals({5, -0.0, 12, 1, 2, 3});

Fingerprint triangle_fingerprint() {
  const CsrWords as_csr{3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1}, triangle_words};
  return list_fingerprint(as_csr);
}

// --- A 2 x 3 result on a graph without a mask (15.3.3) ---------------------

CsrWords two_by_three() { return {2, 3, {0, 2, 3}, {0, 2, 1}, reals({-1.5, 7, 0.25})}; }

const CaseLabel graph_none{"plus-second/none", 1, false};

Verdict check_two_by_three(CsrWords result) {
  UnmaskedRun run{2, 3, &result, 1};
  return check_unmasked(semiring("plus-second"), run, Expected{list_fingerprint(two_by_three())},
                        graph_none);
}

// --- Accepted results -------------------------------------------------------

TEST(SpgemmCheck, MaskedCorrectIsOk) { expect_ok(check_rect_masked(rect_masked_expected)); }

TEST(SpgemmCheck, MaskedNegativeZeroIsAccepted) {
  // The driver converts c with ValueTraits, which maps -0.0 to the word 0.
  auto words = rect_masked_expected;
  words[5] = canonical_bits(-0.0);
  expect_ok(check_rect_masked(words));
  // A full result compares the values with ==, so the bits of -0.0 pass too
  // (15.4.3).
  words[5] = 0x8000000000000000ULL;
  expect_ok(check_rect_masked(words));
}

TEST(SpgemmCheck, MaskWithoutEntriesIsOk) {
  const CsrMatrix<pattern_t> zeros(4, 5, {0, 0, 0, 0, 0}, {});
  expect_ok(check_masked(semiring("plus-pair"), MaskedRun{zeros.view(), {}, 1},
                         Expected{std::vector<std::uint64_t>{}},
                         CaseLabel{"rect/plus-pair/zeros", 1, true}));
}

TEST(SpgemmCheck, UnmaskedRowsInAnotherOrderAreOk) {
  CsrWords result = rect_unsorted();
  UnmaskedRun run{4, 5, &result, 1};
  expect_ok(check_unmasked(semiring("plus-times"), run, full_of(rect_expected()), rect_none));
  EXPECT_EQ(run.structure, Structure::sorted);
  // The rows are sorted in place, with their words.
  EXPECT_EQ(result.col_idx, rect_expected().col_idx);
  EXPECT_EQ(result.words, rect_expected().words);
}

TEST(SpgemmCheck, UnmaskedNoRowsOrNoColumns) {
  // A 0 x 4 result (no-rows) and a 3 x 0 result (no-columns).
  CsrWords no_rows{0, 4, {0}, {}, {}};
  UnmaskedRun run{0, 4, &no_rows, 1};
  expect_ok(check_unmasked(semiring("plus-pair"), run, full_of(no_rows),
                           CaseLabel{"no-rows/plus-pair/none", 1, true}));
  CsrWords no_columns{3, 0, {0, 0, 0, 0}, {}, {}};
  UnmaskedRun run2{3, 0, &no_columns, 1};
  expect_ok(check_unmasked(semiring("plus-pair"), run2, full_of(no_columns),
                           CaseLabel{"no-columns/plus-pair/none", 1, true}));
}

TEST(SpgemmCheck, UnmaskedGraphCorrectIsOk) {
  CsrWords result{2, 3, {0, 2, 3}, {2, 0, 1}, reals({7, -1.5, 0.25})};
  expect_ok(check_two_by_three(std::move(result)));
}

// --- Golden fingerprints (15.3.3) -------------------------------------------

TEST(SpgemmFingerprint, GoldenMaskedTriangle) {
  const CsrMatrix<pattern_t> mask = triangle();
  const Fingerprint fp = masked_fingerprint(mask.view(), triangle_words);
  EXPECT_EQ(fp.entries, 6);
  EXPECT_EQ(fp.blocks[21], 0x78ee8ab6cea44f69ULL);
  EXPECT_EQ(fp.blocks[42], 0x7c6aacfdb9094e56ULL);
  EXPECT_EQ(fp.blocks[63], 0x8acb946c9d791ea3ULL);
  EXPECT_EQ(fp, triangle_fingerprint());
  // +0.0 in place of -0.0 gives the same blocks.
  EXPECT_EQ(masked_fingerprint(mask.view(), reals({5, 0.0, 12, 1, 2, 3})), fp);
}

TEST(SpgemmFingerprint, GoldenMaskedTriangleOfCounts) {
  const CsrMatrix<pattern_t> mask = triangle();
  const std::vector<std::uint64_t> ones(6, integer(1));
  const Fingerprint fp = masked_fingerprint(mask.view(), ones);
  EXPECT_EQ(fp.blocks[21], 0x3b5d99bc8059e5e3ULL);
  EXPECT_EQ(fp.blocks[42], 0x887108b4149214f9ULL);
  EXPECT_EQ(fp.blocks[63], 0x4835810557c4fe1aULL);
}

TEST(SpgemmFingerprint, GoldenCsrBeforeAndAfterTheSort) {
  const CsrWords sorted = two_by_three();
  const Fingerprint fp = csr_fingerprint(sorted);
  EXPECT_EQ(fp.entries, 3);
  EXPECT_EQ(fp.blocks[31], 0x3f0bf0df0cfc0decULL);
  EXPECT_EQ(fp.blocks[63], 0x706481581f5de5ccULL);
  EXPECT_EQ(fp, list_fingerprint(sorted));

  CsrWords unsorted{2, 3, {0, 2, 3}, {2, 0, 1}, reals({7, -1.5, 0.25})};
  sort_rows(unsorted);
  EXPECT_EQ(unsorted.col_idx, sorted.col_idx);
  EXPECT_EQ(unsorted.words, sorted.words);
  EXPECT_EQ(csr_fingerprint(unsorted), fp);
}

TEST(SpgemmFingerprint, RefusesBrokenInputs) {
  const CsrMatrix<pattern_t> mask = triangle();
  EXPECT_THROW(static_cast<void>(masked_fingerprint(mask.view(), reals({1, 2}))),
               std::invalid_argument);
  CsrWords broken{2, 3, {0, 2}, {0, 2}, reals({1, 2})};
  EXPECT_THROW(static_cast<void>(csr_fingerprint(broken)), std::invalid_argument);
  EXPECT_THROW(sort_rows(broken), std::invalid_argument);
  // Two equal columns are not after each other (13.19).
  const CsrWords twice{1, 3, {0, 2}, {1, 1}, reals({1, 2})};
  EXPECT_THROW(static_cast<void>(csr_fingerprint(twice)), std::invalid_argument);
}

TEST(SpgemmCheck, RefusesWordsThatDoNotFitTheMask) {
  const CsrMatrix<pattern_t> mask = rect_mask();
  const std::vector<std::uint64_t> words(3, half);
  EXPECT_THROW(
      static_cast<void>(check_masked(semiring("plus-times"), MaskedRun{mask.view(), words, 1},
                                     Expected{rect_masked_expected}, rect_random)),
      std::invalid_argument);
  const std::vector<std::uint64_t> short_expected(3, 0);
  EXPECT_THROW(static_cast<void>(check_masked(semiring("plus-times"),
                                              MaskedRun{mask.view(), rect_masked_expected, 1},
                                              Expected{short_expected}, rect_random)),
               std::invalid_argument);
}

// --- T (10.6) ----------------------------------------------------------------

TEST(SpgemmCheck, TimerWithAMask) {
  expect_fail(check_rect_masked(rect_masked_expected, 0),
              "timer line: 0 kernel calls; the first line of each kernel function must be the "
              "timer line");
  expect_fail(check_rect_masked(rect_masked_expected, 2),
              "timer line: 2 kernel calls; each kernel function must have exactly one timer line, "
              "as its first line");
}

TEST(SpgemmCheck, TimerWithoutAMask) {
  expect_fail(check_rect(rect_expected(), 0),
              "timer line: 0 kernel calls; the first line of each kernel function must be the "
              "timer line");
  expect_fail(check_rect(rect_expected(), 2),
              "timer line: 2 kernel calls; each kernel function must have exactly one timer line, "
              "as its first line");
}

// --- K2.1 (15.4.2) -----------------------------------------------------------

TEST(SpgemmCheck, K21WrongRows) {
  const CsrWords r{3, 5, {0, 2, 5, 6}, {1, 4, 0, 2, 3, 4}, reals({3, 5, 2, 17, 4, 1})};
  expect_fail(check_rect(r),
              "K2.1: the result has 3 rows and 5 columns; expected 4 rows and 5 columns");
}

TEST(SpgemmCheck, K21WrongColumns) {
  CsrWords r = rect_expected();
  r.cols = 7;
  expect_fail(check_rect(r),
              "K2.1: the result has 4 rows and 7 columns; expected 4 rows and 5 columns");
}

TEST(SpgemmCheck, K21DefaultResultOfTheSkeleton) {
  expect_fail(check_rect(CsrWords{}),
              "K2.1: the result has 0 rows and 0 columns; expected 4 rows and 5 columns");
}

TEST(SpgemmCheck, K21RowPtrLength) {
  CsrWords r = rect_expected();
  r.row_ptr = {0, 2, 5, 6};
  expect_fail(check_rect(r), "K2.1: row_ptr has 4 entries; expected 5 (rows + 1)");
}

TEST(SpgemmCheck, K21RowPtrStart) {
  CsrWords r = rect_expected();
  r.row_ptr = {1, 2, 5, 5, 6};
  expect_fail(check_rect(r), "K2.1: row_ptr[0] is 1; expected 0");
}

TEST(SpgemmCheck, K21RowPtrDecreases) {
  CsrWords r = rect_expected();
  r.row_ptr = {0, 2, 5, 4, 6};
  expect_fail(check_rect(r), "K2.1: row_ptr decreases at row 2, from 5 to 4");
}

TEST(SpgemmCheck, K21EndAgainstColIdx) {
  CsrWords r = rect_expected();
  r.col_idx.push_back(0);
  expect_fail(check_rect(r), "K2.1: row_ptr ends with 6; col_idx has 7 entries and values has 6");
}

TEST(SpgemmCheck, K21EndAgainstValues) {
  CsrWords r = rect_expected();
  r.words.push_back(real(1));
  expect_fail(check_rect(r), "K2.1: row_ptr ends with 6; col_idx has 6 entries and values has 7");
}

// --- K2.2 (15.4.2) -----------------------------------------------------------

TEST(SpgemmCheck, K22ColumnBelowZero) {
  CsrWords r = rect_unsorted();
  r.col_idx[3] = -1;  // (1, 0) becomes (1, -1)
  expect_fail(check_rect(r), "K2.2: row 1 has the column -1; the result has 5 columns");
}

TEST(SpgemmCheck, K22ColumnEqualToCols) {
  CsrWords r = rect_unsorted();
  r.col_idx[0] = 5;  // (0, 4) becomes (0, 5)
  expect_fail(check_rect(r), "K2.2: row 0 has the column 5; the result has 5 columns");
}

TEST(SpgemmCheck, K22ColumnTwoTimes) {
  // Row 1 is (1, 3), (1, 0), (1, 3): the two 3 are not next to each other
  // before the sort.
  CsrWords r = rect_unsorted();
  r.col_idx[4] = 3;
  expect_fail(check_rect(r), "K2.2: row 1 has the column 3 two times");
}

// --- K2.3, small case with a mask (15.4.3) -----------------------------------

TEST(SpgemmCheck, K23MaskedWrongValue) {
  auto words = rect_masked_expected;
  words[7] = real(8);
  expect_fail(check_rect_masked(words),
              "K2.3: case rect/plus-times/random, row 2, column 4: expected 7, calculated 8");
}

TEST(SpgemmCheck, K23MaskedKeptSentinel) {
  auto words = rect_masked_expected;
  words[4] = half;
  expect_fail(check_rect_masked(words),
              "K2.3: case rect/plus-times/random, row 1, column 4: expected 12, calculated 0.5");

  const CsrMatrix<pattern_t> mask = rect_mask();
  const std::vector<std::uint64_t> counts{1, 2, 3, 1, 1, 0, 2, 1, 0, 4};
  std::vector<std::uint64_t> got = counts;
  got[5] = int_min;
  expect_fail(check_masked(semiring("plus-pair"), MaskedRun{mask.view(), got, 1}, Expected{counts},
                           CaseLabel{"rect/plus-pair/random", 1, true}),
              "K2.3: case rect/plus-pair/random, row 2, column 1: expected 0, calculated "
              "-9223372036854775808");
}

// --- K2.3, small case without a mask (15.4.3) --------------------------------

TEST(SpgemmCheck, K23MissingEntry) {
  const CsrWords r{4, 5, {0, 2, 4, 4, 5}, {1, 4, 0, 3, 4}, reals({3, 5, 2, 4, 1})};
  expect_fail(check_rect(r),
              "K2.3: case rect/plus-times/none, row 1, column 2: expected 17, calculated no entry");
  // The last entry of a row is missing.
  const CsrWords last{4, 5, {0, 1, 4, 4, 5}, {1, 0, 2, 3, 4}, reals({3, 2, 17, 4, 1})};
  expect_fail(check_rect(last),
              "K2.3: case rect/plus-times/none, row 0, column 4: expected 5, calculated no entry");
}

TEST(SpgemmCheck, K23ExtraEntry) {
  const CsrWords r{4, 5, {0, 2, 5, 6, 7}, {1, 4, 0, 2, 3, 1, 4}, reals({3, 5, 2, 17, 4, 5, 1})};
  expect_fail(check_rect(r),
              "K2.3: case rect/plus-times/none, row 2, column 1: expected no entry, calculated 5");
  const CsrWords middle{
      4, 5, {0, 3, 6, 6, 7}, {1, 2, 4, 0, 2, 3, 4}, reals({3, 9, 5, 2, 17, 4, 1})};
  expect_fail(check_rect(middle),
              "K2.3: case rect/plus-times/none, row 0, column 2: expected no entry, calculated 9");
}

TEST(SpgemmCheck, K23WrongValue) {
  CsrWords r = rect_unsorted();
  r.words[2] = real(9);  // (1, 3): 4 becomes 9
  expect_fail(check_rect(r),
              "K2.3: case rect/plus-times/none, row 1, column 3: expected 4, calculated 9");
}

// --- K2.3 on a graph (15.4.3) ------------------------------------------------

TEST(SpgemmCheck, K23GraphWrongBlockWithAMask) {
  const CsrMatrix<pattern_t> mask = triangle();
  auto words = triangle_words;
  words[3] = real(9);  // (1, 2): 1 becomes 9
  expect_fail(check_masked(semiring("plus-times"), MaskedRun{mask.view(), words, 1},
                           Expected{triangle_fingerprint()}, CaseLabel{"plus-times/a", 1, false}),
              "K2.3: case plus-times/a, block 42 (rows 1 to 1): expected block hash "
              "7c6aacfdb9094e56, calculated 8cf496ea902d491d; seed 1");
}

TEST(SpgemmCheck, K23GraphWrongBlockWithoutAMask) {
  CsrWords r = two_by_three();
  r.words[2] = real(0.5);
  expect_fail(check_two_by_three(r),
              "K2.3: case plus-second/none, block 63 (rows 1 to 1): expected block hash "
              "706481581f5de5cc, calculated 68f346a45f726a7d; seed 1");
}

TEST(SpgemmCheck, K23GraphOtherCountWithoutAMaskFails) {
  const CsrWords r{2, 3, {0, 3, 4}, {0, 1, 2, 1}, reals({-1.5, 1, 7, 0.25})};
  expect_fail(check_two_by_three(r),
              "K2.3: case plus-second/none: the result has 4 entries; expected 3; first wrong "
              "block 31 (rows 0 to 0); seed 1");
}

TEST(SpgemmCheck, K23GraphOtherCountWithAMaskIsSkip) {
  // The record does not fit the mask of this framework version (13.18).
  Fingerprint other = triangle_fingerprint();
  other.entries = 7;
  const CsrMatrix<pattern_t> mask = triangle();
  expect_skip(check_masked(semiring("plus-times"), MaskedRun{mask.view(), triangle_words, 1},
                           Expected{other}, CaseLabel{"plus-times/a", 1, false}),
              kernels::reference_does_not_fit);
}

TEST(SpgemmCheck, GraphResultsOfTheOtherSemirings) {
  const CsrMatrix<pattern_t> mask = triangle();
  const std::vector<std::uint64_t> ones(6, integer(1));
  const Fingerprint expected = masked_fingerprint(mask.view(), ones);
  expect_ok(check_masked(semiring("plus-pair"), MaskedRun{mask.view(), ones, 1}, Expected{expected},
                         CaseLabel{"plus-pair/a", 1, false}));
}

// --- skip reasons (13.18; 15.4.2: T, K2.1 and K2.2 also run without data) ---

TEST(SpgemmCheck, SkipReasonsOfTheReferenceData) {
  ReferenceData data(0x1234, 5);
  data.add_integer(std::string(part_name), "input-rule", input_rule);
  data.add_fingerprint(std::string(part_name), "plus-times/a", triangle_fingerprint());
  ReferenceData other_rule(0x1234, 1);
  other_rule.add_integer(std::string(part_name), "input-rule", 2);
  ReferenceData no_record(0x1234, 1);
  no_record.add_integer(std::string(part_name), "input-rule", input_rule);

  const auto resolve = [](const ReferenceData* d, std::optional<offset_t> checked) {
    return kernels::resolve_graph_expected(d, part_name, input_rule, "plus-times/a", 1, checked);
  };
  const std::vector<std::pair<Expected, std::string>> reasons{
      {resolve(nullptr, 6), "no reference data for this graph"},
      {resolve(&data, 6),
       "the reference data is for seed 5; this run uses seed 1; use --reference"},
      {resolve(&other_rule, 6), std::string(kernels::reference_does_not_fit)},
      {resolve(&no_record, 6), "the reference data has no record 'spgemm plus-times/a'"},
  };
  const CsrMatrix<pattern_t> mask = triangle();
  for (const auto& [expected, reason] : reasons) {
    SCOPED_TRACE(reason);
    expect_skip(check_masked(semiring("plus-times"), MaskedRun{mask.view(), triangle_words, 1},
                             expected, CaseLabel{"plus-times/a", 1, false}),
                reason);
    CsrWords result = two_by_three();
    UnmaskedRun run{2, 3, &result, 1};
    expect_skip(check_unmasked(semiring("plus-second"), run, expected, graph_none), reason);
  }

  // A masked record with another entry count does not fit (resolved before
  // the runs, 15.4.3).
  ReferenceData seven(0x1234, 1);
  seven.add_integer(std::string(part_name), "input-rule", input_rule);
  Fingerprint other = triangle_fingerprint();
  other.entries = 7;
  seven.add_fingerprint(std::string(part_name), "plus-times/a", other);
  EXPECT_EQ(resolve(&seven, 6).skip_reason, kernels::reference_does_not_fit);
}

TEST(SpgemmCheck, PropertiesBeforeTheSkip) {
  const Expected none{std::string(kernels::no_reference_data)};
  const CsrMatrix<pattern_t> mask = triangle();
  EXPECT_EQ(check_masked(semiring("plus-times"), MaskedRun{mask.view(), triangle_words, 0}, none,
                         CaseLabel{"plus-times/a", 1, false})
                .status,
            Status::fail);
  CsrWords broken = two_by_three();
  broken.row_ptr[0] = 1;
  UnmaskedRun run{2, 3, &broken, 1};
  expect_fail(check_unmasked(semiring("plus-second"), run, none, graph_none),
              "K2.1: row_ptr[0] is 1; expected 0");
  CsrWords twice{2, 3, {0, 2, 3}, {2, 2, 1}, reals({7, -1.5, 0.25})};
  UnmaskedRun run2{2, 3, &twice, 1};
  expect_fail(check_unmasked(semiring("plus-second"), run2, none, graph_none),
              "K2.2: row 0 has the column 2 two times");
}

// --- structure after a failure (15.4.1, 15.6.5) ------------------------------

TEST(SpgemmCheck, StructureAfterATimerFailureIsSorted) {
  CsrWords result = rect_unsorted();
  UnmaskedRun run{4, 5, &result, 0};
  EXPECT_EQ(check_unmasked(semiring("plus-times"), run, full_of(rect_expected()), rect_none).status,
            Status::fail);
  EXPECT_EQ(run.structure, Structure::sorted);
  EXPECT_EQ(result.col_idx, rect_expected().col_idx);
}

TEST(SpgemmCheck, StructureAfterAK21FailureIsBroken) {
  Structure structure = Structure::not_checked;
  CsrWords r = rect_unsorted();
  r.row_ptr = {0, 2, 5, 4, 6};
  static_cast<void>(check_rect(r, 1, &structure));
  EXPECT_EQ(structure, Structure::broken);
  // K2.1 also runs when T fails.
  structure = Structure::not_checked;
  static_cast<void>(check_rect(r, 0, &structure));
  EXPECT_EQ(structure, Structure::broken);
}

TEST(SpgemmCheck, StructureAfterAK22FailureIsSorted) {
  Structure structure = Structure::not_checked;
  CsrWords r = rect_unsorted();
  r.col_idx[4] = 3;
  static_cast<void>(check_rect(r, 1, &structure));
  EXPECT_EQ(structure, Structure::sorted);
}

// --- stored_masked_products (15.3.6) ----------------------------------------

TEST(SpgemmStoredProducts, RecordOfAnySeed) {
  ReferenceData data(0x1234, 7);  // another seed than the run: the count has no values
  data.add_integer(std::string(part_name), "input-rule", input_rule);
  data.add_integer(std::string(part_name), std::string(masked_products_key), 1234567890123);
  EXPECT_EQ(stored_masked_products(&data), std::optional<offset_t>(1234567890123));
}

TEST(SpgemmStoredProducts, NoValue) {
  EXPECT_EQ(stored_masked_products(nullptr), std::nullopt);

  ReferenceData other_rule(0x1234, 1);
  other_rule.add_integer(std::string(part_name), "input-rule", input_rule + 1);
  other_rule.add_integer(std::string(part_name), std::string(masked_products_key), 6);
  EXPECT_EQ(stored_masked_products(&other_rule), std::nullopt);

  ReferenceData no_rule(0x1234, 1);
  no_rule.add_integer(std::string(part_name), std::string(masked_products_key), 6);
  EXPECT_EQ(stored_masked_products(&no_rule), std::nullopt);

  ReferenceData absent(0x1234, 1);
  absent.add_integer(std::string(part_name), "input-rule", input_rule);
  EXPECT_EQ(stored_masked_products(&absent), std::nullopt);

  ReferenceData other_kind(0x1234, 1);
  other_kind.add_integer(std::string(part_name), "input-rule", input_rule);
  other_kind.add_real(std::string(part_name), std::string(masked_products_key), 6.0);
  EXPECT_EQ(stored_masked_products(&other_kind), std::nullopt);

  ReferenceData rule_kind(0x1234, 1);
  rule_kind.add_real(std::string(part_name), "input-rule", 1.0);
  rule_kind.add_integer(std::string(part_name), std::string(masked_products_key), 6);
  EXPECT_EQ(stored_masked_products(&rule_kind), std::nullopt);

  ReferenceData negative(0x1234, 1);
  negative.add_integer(std::string(part_name), "input-rule", input_rule);
  negative.add_integer(std::string(part_name), std::string(masked_products_key), -6);
  EXPECT_EQ(stored_masked_products(&negative), std::nullopt);

  // A record of K1 does not count.
  ReferenceData k1(0x1234, 1);
  k1.add_integer("spmv", "input-rule", 1);
  k1.add_integer("spmv", std::string(masked_products_key), 6);
  EXPECT_EQ(stored_masked_products(&k1), std::nullopt);
}

// --- Random results (rules/layer-1/test-discipline.md, "Randomized Tests") --

// A sorted random result: each position with the probability 1/3, an
// integer value from -1000 to 1000 (the test values of 11.3 are integers).
CsrWords random_result(Rng& rng) {
  CsrWords r;
  r.rows = static_cast<index_t>(rng.below(12));
  r.cols = static_cast<index_t>(2 + rng.below(10));
  r.row_ptr.push_back(0);
  for (index_t i = 0; i < r.rows; ++i) {
    for (index_t j = 0; j < r.cols; ++j) {
      if (rng.below(3) == 0) {
        r.col_idx.push_back(j);
        r.words.push_back(
            real(static_cast<double>(static_cast<std::int64_t>(rng.below(2001)) - 1000)));
      }
    }
    r.row_ptr.push_back(static_cast<offset_t>(r.col_idx.size()));
  }
  return r;
}

void shuffle_rows(CsrWords& r, Rng& rng) {
  for (std::size_t i = 0; i + 1 < r.row_ptr.size(); ++i) {
    const auto begin = static_cast<std::size_t>(r.row_ptr[i]);
    const auto end = static_cast<std::size_t>(r.row_ptr[i + 1]);
    for (std::size_t k = end; k > begin + 1; --k) {
      const std::size_t other = begin + static_cast<std::size_t>(rng.below(k - begin));
      std::swap(r.col_idx[k - 1], r.col_idx[other]);
      std::swap(r.words[k - 1], r.words[other]);
    }
  }
}

std::size_t row_of(const CsrWords& r, std::size_t k) {
  std::size_t i = 0;
  while (static_cast<std::size_t>(r.row_ptr[i + 1]) <= k) {
    ++i;
  }
  return i;
}

// A column that row i does not have, or no value.
std::optional<index_t> free_column(const CsrWords& r, std::size_t i, Rng& rng) {
  std::vector<index_t> free;
  for (index_t j = 0; j < r.cols; ++j) {
    bool used = false;
    for (auto k = static_cast<std::size_t>(r.row_ptr[i]);
         k < static_cast<std::size_t>(r.row_ptr[i + 1]); ++k) {
      used = used || r.col_idx[k] == j;
    }
    if (!used) {
      free.push_back(j);
    }
  }
  if (free.empty()) {
    return std::nullopt;
  }
  return free[static_cast<std::size_t>(rng.below(free.size()))];
}

void insert_entry(CsrWords& r, std::size_t i, index_t col, std::uint64_t word) {
  const auto at = static_cast<std::ptrdiff_t>(r.row_ptr[i + 1]);
  r.col_idx.insert(r.col_idx.begin() + at, col);
  r.words.insert(r.words.begin() + at, word);
  for (std::size_t k = i + 1; k < r.row_ptr.size(); ++k) {
    ++r.row_ptr[k];
  }
}

void erase_entry(CsrWords& r, std::size_t k) {
  const std::size_t i = row_of(r, k);
  r.col_idx.erase(r.col_idx.begin() + static_cast<std::ptrdiff_t>(k));
  r.words.erase(r.words.begin() + static_cast<std::ptrdiff_t>(k));
  for (std::size_t j = i + 1; j < r.row_ptr.size(); ++j) {
    --r.row_ptr[j];
  }
}

Verdict check_random(CsrWords result, const CsrWords& expected, const Expected& reference) {
  UnmaskedRun run{expected.rows, expected.cols, &result, 1};
  return check_unmasked(semiring("plus-times"), run, reference,
                        CaseLabel{"random/plus-times/none", 1, true});
}

TEST(SpgemmCheck, RandomResults) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    const CsrWords expected = random_result(rng);
    const Fingerprint fp = list_fingerprint(expected);
    EXPECT_EQ(csr_fingerprint(expected), fp);

    // A correct result with each row in a random order passes, and the
    // check sorts it.
    CsrWords correct = expected;
    shuffle_rows(correct, rng);
    UnmaskedRun run{expected.rows, expected.cols, &correct, 1};
    expect_ok(check_unmasked(semiring("plus-times"), run, full_of(expected),
                             CaseLabel{"random/plus-times/none", 1, true}));
    EXPECT_EQ(correct.col_idx, expected.col_idx);
    EXPECT_EQ(correct.words, expected.words);
    CsrWords correct2 = expected;
    shuffle_rows(correct2, rng);
    expect_ok(check_random(correct2, expected, Expected{fp}));

    if (expected.col_idx.empty()) {
      continue;
    }
    // One random change; each kind fails with its property.
    const auto k = static_cast<std::size_t>(rng.below(expected.col_idx.size()));
    const std::size_t i = row_of(expected, k);
    const std::string row_text = "row " + std::to_string(i) + ", column ";
    CsrWords changed = expected;
    std::string property = "K2.3: case random/plus-times/none, " + row_text;
    switch (rng.below(5)) {
      case 0:  // a value
        changed.words[k] = real(double_of_bits(changed.words[k]) + 1);
        break;
      case 1: {  // a column
        const std::optional<index_t> col = free_column(expected, i, rng);
        if (!col.has_value()) {
          continue;
        }
        changed.col_idx[k] = *col;
        break;
      }
      case 2: {  // an extra entry
        const std::optional<index_t> col = free_column(expected, i, rng);
        if (!col.has_value()) {
          continue;
        }
        insert_entry(changed, i, *col, real(1));
        break;
      }
      case 3:  // a missing entry
        erase_entry(changed, k);
        break;
      default:  // a column outside the result
        changed.col_idx[k] = expected.cols;
        property =
            "K2.2: row " + std::to_string(i) + " has the column " + std::to_string(expected.cols);
        break;
    }
    shuffle_rows(changed, rng);
    const Verdict full = check_random(changed, expected, full_of(expected));
    EXPECT_EQ(full.status, Status::fail);
    EXPECT_EQ(full.message.rfind(property, 0), 0U) << full.message;
    const Verdict hashed = check_random(changed, expected, Expected{fp});
    EXPECT_EQ(hashed.status, Status::fail);
    EXPECT_EQ(hashed.message.rfind(property.substr(0, 4), 0), 0U) << hashed.message;
  }
}

}  // namespace
}  // namespace sagmal::spgemm
