// The check of one K1 run (docs/architecture.md, 13.18 and 13.19). Each
// negative test violates exactly one property, and the message names it
// (rules/layer-2/sagmal-framework.md, part 1). No test calculates a product:
// all expected values are fixed.

#include "sagmal/kernels/internal/spmv_check.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"

namespace sagmal::spmv {
namespace {

const TestSemiringInfo& semiring(std::string_view key) { return *find_test_semiring(key); }

std::uint64_t real(double v) { return canonical_bits(v); }
std::uint64_t integer(std::int64_t v) { return static_cast<std::uint64_t>(v); }

const std::uint64_t half = real(0.5);  // the sentinel of plus-times (13.17)

Verdict check_full(const TestSemiringInfo& s, const std::vector<std::uint64_t>& y,
                   const std::vector<mask_t>& mask, const std::vector<std::uint64_t>& expected,
                   std::int64_t calls = 1) {
  return check_spmv(s, CheckInput{y, mask, calls}, Expected{expected},
                    CaseLabel{"wide/plus-times/random", 1, true});
}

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

// The expected result of the plus-times tests: rows 0, 2, 3 checked; row 1
// has mask 0 and the value '.' (word 0).
const std::vector<mask_t> mask_1011{1, 0, 1, 1};
const std::vector<std::uint64_t> expected_pt{real(-17), 0, real(4), real(0)};
const std::vector<std::uint64_t> correct_pt{real(-17), half, real(4), real(0)};

// --- Accepted results ------------------------------------------------------

TEST(KernelsCheck, CorrectResultIsOk) {
  expect_ok(check_full(semiring("plus-times"), correct_pt, mask_1011, expected_pt));
}

TEST(KernelsCheck, NegativeZeroIsAccepted) {
  // The driver converts y with ValueTraits, which maps -0.0 to the word 0;
  // the check compares words.
  auto y = correct_pt;
  y[3] = canonical_bits(-0.0);
  expect_ok(check_full(semiring("plus-times"), y, mask_1011, expected_pt));
}

TEST(KernelsCheck, MaskValueTwoTo255MeansInTheMask) {
  const std::vector<mask_t> mask{200, 0, 2, 255};
  expect_ok(check_full(semiring("plus-times"), correct_pt, mask, expected_pt));
}

TEST(KernelsCheck, NoMaskChecksEachRow) {
  const std::vector<std::uint64_t> expected{real(1), real(2)};
  expect_ok(check_full(semiring("plus-times"), expected, {}, expected));
}

TEST(KernelsCheck, NoRowsIsOk) { expect_ok(check_full(semiring("plus-times"), {}, {}, {})); }

// --- T (10.6) ---------------------------------------------------------------

TEST(KernelsCheck, TimerWithZeroCalls) {
  expect_fail(check_full(semiring("plus-times"), correct_pt, mask_1011, expected_pt, 0),
              "timer line: 0 kernel calls; the first line of each kernel function must be the "
              "timer line");
}

TEST(KernelsCheck, TimerWithTwoCalls) {
  const Verdict v = check_full(semiring("plus-times"), correct_pt, mask_1011, expected_pt, 2);
  EXPECT_EQ(v.status, Status::fail);
  EXPECT_EQ(v.failure, Failure::wrong_result);
  EXPECT_EQ(v.message.rfind("timer line: 2 kernel calls;", 0), 0U) << v.message;
}

TEST(KernelsCheck, TimerRunsWithoutReferenceData) {
  const Verdict v = check_spmv(semiring("plus-times"), CheckInput{correct_pt, mask_1011, 0},
                               Expected{std::string(no_reference_data)},
                               CaseLabel{"plus-times/random", 1, false});
  EXPECT_EQ(v.status, Status::fail);
  EXPECT_EQ(v.message.rfind("timer line: 0", 0), 0U);
}

// --- K1.1 -------------------------------------------------------------------

TEST(KernelsCheck, RowWithMaskZeroWasChanged) {
  auto y = correct_pt;
  y[1] = real(12);
  expect_fail(check_full(semiring("plus-times"), y, mask_1011, expected_pt),
              "K1.1: row 1 has mask 0 and was changed from 0.5 to 12");
}

TEST(KernelsCheck, K11RunsWithoutReferenceData) {
  auto y = correct_pt;
  y[1] = real(0);
  const Verdict v = check_spmv(semiring("plus-times"), CheckInput{y, mask_1011, 1},
                               Expected{std::string(no_reference_data)},
                               CaseLabel{"plus-times/random", 1, false});
  EXPECT_EQ(v.status, Status::fail);
  EXPECT_EQ(v.message, "K1.1: row 1 has mask 0 and was changed from 0.5 to 0");
}

TEST(KernelsCheck, PairSentinelChangedInOneMember) {
  const auto& s = semiring("max-second-pair");
  const std::vector<std::uint64_t> y{s.prefill_words[0], 5};  // second member changed
  const std::vector<std::uint64_t> expected{0, 0};
  expect_fail(check_full(s, y, {0}, expected),
              "K1.1: row 0 has mask 0 and was changed from (9223372036854775807, 0) to "
              "(9223372036854775807, 5)");
}

// --- K1.2 with the full result ------------------------------------------------

TEST(KernelsCheck, OneWrongRow) {
  auto y = correct_pt;
  y[2] = real(5);
  expect_fail(check_full(semiring("plus-times"), y, mask_1011, expected_pt),
              "K1.2: case wide/plus-times/random, row 2: expected 4, calculated 5");
}

TEST(KernelsCheck, RowKeepsTheSentinel) {
  auto y = correct_pt;
  y[0] = half;
  expect_fail(check_full(semiring("plus-times"), y, mask_1011, expected_pt),
              "K1.2: case wide/plus-times/random, row 0: expected -17, calculated 0.5");
}

TEST(KernelsCheck, NegatedValue) {
  auto y = correct_pt;
  y[0] = real(17);
  expect_fail(check_full(semiring("plus-times"), y, mask_1011, expected_pt),
              "K1.2: case wide/plus-times/random, row 0: expected -17, calculated 17");
}

TEST(KernelsCheck, WrongFirstMemberOfAPair) {
  const auto& s = semiring("max-second-pair");
  const std::vector<std::uint64_t> expected{integer(4), integer(-2)};
  const std::vector<std::uint64_t> y{integer(3), integer(-2)};
  expect_fail(check_full(s, y, {}, expected),
              "K1.2: case wide/plus-times/random, row 0: expected (4, -2), calculated (3, -2)");
}

TEST(KernelsCheck, WrongSecondMemberOfAPair) {
  const auto& s = semiring("max-weight-index");
  const std::vector<std::uint64_t> expected{real(1024), integer(9)};
  const std::vector<std::uint64_t> y{real(1024), integer(4)};
  expect_fail(check_full(s, y, {}, expected),
              "K1.2: case wide/plus-times/random, row 0: expected (1024, 9), calculated (1024, 4)");
}

TEST(KernelsCheck, IntegerValues) {
  const auto& s = semiring("min-second");
  const std::vector<std::uint64_t> expected{integer(-5), integer(2147483647)};
  std::vector<std::uint64_t> y = expected;
  expect_ok(check_full(s, y, {}, expected));
  y[1] = integer(-2147483648LL);
  expect_fail(check_full(s, y, {}, expected),
              "K1.2: case wide/plus-times/random, row 1: expected 2147483647, calculated "
              "-2147483648");
}

TEST(KernelsCheck, SizesThatDoNotFitThrow) {
  const auto& s = semiring("max-second-pair");
  EXPECT_THROW(static_cast<void>(check_full(s, {1, 2, 3}, {}, {1, 2, 3})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(check_full(semiring("plus-times"), {1, 2}, {1}, {1, 2})),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(check_full(semiring("plus-times"), {1, 2}, {}, {1})),
               std::invalid_argument);
}

// --- K1.2 with a fingerprint (13.18, 13.19) -----------------------------------

constexpr index_t big = 1000;

std::vector<std::uint64_t> fixed_result() {
  std::vector<std::uint64_t> y(big);
  for (index_t i = 0; i < big; ++i) {
    y[static_cast<std::size_t>(i)] = real((i % 7) - 3);
  }
  return y;
}

Fingerprint fingerprint_of(const std::vector<std::uint64_t>& y, const std::vector<mask_t>& mask) {
  std::vector<FingerprintEntry> entries;
  for (index_t i = 0; i < big; ++i) {
    const auto k = static_cast<std::size_t>(i);
    if (mask.empty() || mask[k] != 0) {
      entries.push_back({i, 0, std::span<const std::uint64_t>(y).subspan(k, 1)});
    }
  }
  return fingerprint(big, entries);
}

Verdict check_graph(const std::vector<std::uint64_t>& y, const std::vector<mask_t>& mask,
                    const Fingerprint& expected) {
  return check_spmv(semiring("plus-times"), CheckInput{y, mask, 1}, Expected{expected},
                    CaseLabel{"plus-times/random", 7, false});
}

TEST(KernelsCheck, FingerprintAccepts) {
  const auto y = fixed_result();
  expect_ok(check_graph(y, {}, fingerprint_of(y, {})));
  std::vector<mask_t> mask(big, 1);
  mask[500] = 0;
  auto masked_y = y;
  masked_y[500] = half;
  expect_ok(check_graph(masked_y, mask, fingerprint_of(y, mask)));
}

TEST(KernelsCheck, FingerprintNamesTheFirstWrongBlock) {
  const auto y = fixed_result();
  const Fingerprint expected = fingerprint_of(y, {});
  auto wrong = y;
  wrong[40] = real(100);  // block 2 has rows 31 to 45
  const Fingerprint got = fingerprint_of(wrong, {});
  const std::string message =
      "K1.2: case plus-times/random, block 2 (rows 31 to 45): expected "
      "block hash " +
      text::format_hex16(expected.blocks[2]) + ", calculated " + text::format_hex16(got.blocks[2]) +
      "; seed 7";
  expect_fail(check_graph(wrong, {}, expected), message);
}

TEST(KernelsCheck, FingerprintWithAnotherCountIsSkip) {
  const auto y = fixed_result();
  Fingerprint expected = fingerprint_of(y, {});
  expected.entries += 1;
  const Verdict v = check_graph(y, {}, expected);
  EXPECT_EQ(v.status, Status::skip);
  EXPECT_EQ(v.message, reference_does_not_fit);
}

TEST(KernelsCheck, SkipReasonAfterTAndK11) {
  const Verdict v = check_spmv(semiring("plus-times"), CheckInput{correct_pt, mask_1011, 1},
                               Expected{std::string(no_reference_data)},
                               CaseLabel{"plus-times/random", 1, false});
  EXPECT_EQ(v.status, Status::skip);
  EXPECT_EQ(v.failure, Failure::none);
  EXPECT_EQ(v.message, "no reference data for this graph");
}

// --- The skip reasons of 13.18 ----------------------------------------------------

ReferenceData reference(std::uint64_t seed) {
  ReferenceData data(0x1234, seed);
  data.add_integer("spmv", "input-rule", 1);
  Fingerprint fp;
  fp.entries = 3;
  data.add_fingerprint("spmv", "plus-times/random", fp);
  return data;
}

std::string skip_reason(const Expected& e) {
  return e.kind == Expected::Kind::skip ? e.skip_reason : std::string("(no skip)");
}

TEST(KernelsResolve, NoFile) {
  EXPECT_EQ(skip_reason(resolve_graph_expected(nullptr, "plus-times/random", 1, 3)),
            "no reference data for this graph");
}

TEST(KernelsResolve, OtherSeed) {
  const ReferenceData data = reference(1);
  EXPECT_EQ(skip_reason(resolve_graph_expected(&data, "plus-times/random", 7, 3)),
            "the reference data is for seed 1; this run uses seed 7; use --reference");
}

TEST(KernelsResolve, NoRecordForTheKey) {
  const ReferenceData data = reference(1);
  EXPECT_EQ(skip_reason(resolve_graph_expected(&data, "plus-times/none", 1, 3)),
            "the reference data has no record 'spmv plus-times/none'");
}

TEST(KernelsResolve, InputRuleAbsentOrOther) {
  ReferenceData absent(0x1234, 1);
  absent.add_fingerprint("spmv", "plus-times/random", Fingerprint{});
  EXPECT_EQ(skip_reason(resolve_graph_expected(&absent, "plus-times/random", 1, 0)),
            reference_does_not_fit);
  ReferenceData other(0x1234, 1);
  other.add_integer("spmv", "input-rule", 2);
  other.add_fingerprint("spmv", "plus-times/random", Fingerprint{});
  EXPECT_EQ(skip_reason(resolve_graph_expected(&other, "plus-times/random", 1, 0)),
            reference_does_not_fit);
}

ReferenceData parsed(const std::string& text) {
  std::istringstream in(text);
  return parse_reference_data(in, "g.ref", 0x1234);
}

std::string header() { return "sagmal-reference 1\ngraph_hash 0000000000001234\nseed 1\n"; }

TEST(KernelsResolve, RecordOfAnotherKind) {
  // A real in place of a fingerprint, and of the int of the input rule.
  const ReferenceData kind_of_case =
      parsed(header() + "spmv input-rule int 1\nspmv plus-times/random real 2.5\n");
  EXPECT_EQ(skip_reason(resolve_graph_expected(&kind_of_case, "plus-times/random", 1, 3)),
            reference_does_not_fit);
  const ReferenceData kind_of_rule = parsed(header() + "spmv input-rule real 1\n");
  EXPECT_EQ(skip_reason(resolve_graph_expected(&kind_of_rule, "plus-times/random", 1, 3)),
            reference_does_not_fit);
}

TEST(KernelsResolve, CountThatDoesNotFitTheMask) {
  const ReferenceData data = reference(1);
  EXPECT_EQ(skip_reason(resolve_graph_expected(&data, "plus-times/random", 1, 4)),
            reference_does_not_fit);
}

TEST(KernelsResolve, FittingRecordGivesTheFingerprint) {
  const ReferenceData data = reference(1);
  const Expected e = resolve_graph_expected(&data, "plus-times/random", 1, 3);
  ASSERT_EQ(e.kind, Expected::Kind::fingerprint);
  EXPECT_EQ(e.fingerprint.entries, 3);
}

}  // namespace
}  // namespace sagmal::spmv
