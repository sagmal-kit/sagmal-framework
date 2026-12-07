// The inputs of the K1 cases (docs/architecture.md, 13.14, 13.15, 13.17 and
// 13.19): golden values, ranges, the sentinel rule and the value words.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/kernels/internal/spmv_inputs.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"
#include "sagmal/kernels/internal/value_words.hpp"
#include "sagmal/kernels/semiring.hpp"

namespace sagmal::spmv {
namespace {

const TestSemiringInfo& semiring(std::string_view key) {
  const TestSemiringInfo* found = find_test_semiring(key);
  if (found == nullptr) {
    throw std::logic_error("no test semiring " + std::string(key));
  }
  return *found;
}

std::int64_t as_int(std::uint64_t word) { return static_cast<std::int64_t>(word); }

double as_real(std::uint64_t word) { return ValueTraits<double>::read(&word); }

// --- Descriptors (13.14, 13.17) -----------------------------------------

TEST(KernelsSemirings, FiveInCaseOrder) {
  const auto all = test_semirings();
  ASSERT_EQ(all.size(), 5U);
  EXPECT_EQ(all[0].key, "plus-times");
  EXPECT_EQ(all[1].key, "plus-second");
  EXPECT_EQ(all[2].key, "min-second");
  EXPECT_EQ(all[3].key, "max-second-pair");
  EXPECT_EQ(all[4].key, "max-weight-index");
  EXPECT_EQ(find_test_semiring("plus-pair"), nullptr);
}

TEST(KernelsSemirings, DescriptorsAgreeWithTheTypes) {
  EXPECT_TRUE(semiring("plus-times").matrix_values);
  EXPECT_FALSE(semiring("plus-second").matrix_values);
  EXPECT_FALSE(semiring("min-second").matrix_values);
  EXPECT_FALSE(semiring("max-second-pair").matrix_values);
  EXPECT_TRUE(semiring("max-weight-index").matrix_values);

  // zero() of each type gives the zero words of its descriptor.
  std::array<std::uint64_t, 2> w{};
  ValueTraits<double>::write(PlusTimes<double>::zero(), w.data());
  EXPECT_EQ(w[0], semiring("plus-times").zero_words[0]);
  ValueTraits<index_t>::write(MinSecond<index_t, 2147483647>::zero(), w.data());
  EXPECT_EQ(w[0], semiring("min-second").zero_words[0]);
  ValueTraits<Pair<std::int64_t, index_t>>::write(MaxSecond<Pair<std::int64_t, index_t>>::zero(),
                                                  w.data());
  EXPECT_EQ(w, semiring("max-second-pair").zero_words);
  EXPECT_EQ(as_int(w[0]), std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(as_int(w[1]), std::numeric_limits<std::int32_t>::min());
  ValueTraits<Pair<double, index_t>>::write(MaxWeightIndex::zero(), w.data());
  EXPECT_EQ(w, semiring("max-weight-index").zero_words);
  EXPECT_EQ(as_real(w[0]), std::numeric_limits<double>::lowest());
}

TEST(KernelsSemirings, VectorKinds) {
  EXPECT_EQ(x_kind_of(semiring("plus-times")), VectorKind::real);
  EXPECT_EQ(x_kind_of(semiring("plus-second")), VectorKind::real);
  EXPECT_EQ(x_kind_of(semiring("min-second")), VectorKind::integer);
  EXPECT_EQ(x_kind_of(semiring("max-second-pair")), VectorKind::int_int);
  EXPECT_EQ(x_kind_of(semiring("max-weight-index")), VectorKind::integer);
  EXPECT_EQ(vector_kind_of(ValueKind::real_int), VectorKind::real_int);
  EXPECT_TRUE(is_mask_key("values"));
  EXPECT_FALSE(is_mask_key("half"));
}

TEST(KernelsSemirings, PairTieGoesToTheLargerSecond) {
  using P = Pair<double, index_t>;
  EXPECT_EQ(MaxWeightIndex::add(P{3.0, 4}, P{3.0, 9}), (P{3.0, 9}));
  EXPECT_EQ(MaxWeightIndex::add(P{3.0, 9}, P{3.0, 4}), (P{3.0, 9}));
  using Q = Pair<std::int64_t, index_t>;
  EXPECT_EQ(MaxSecond<Q>::add(Q{-2, 5}, Q{-2, 7}), (Q{-2, 7}));
  EXPECT_EQ(MaxSecond<Q>::add(Q{-1, 0}, Q{-2, 7}), (Q{-1, 0}));
}

// The K2 semiring PlusPair (architecture 15.2.3): each product is 1, so the
// result counts the products. It reads no matrix value.
TEST(KernelsSemirings, PlusPairCountsTheProducts) {
  using S = PlusPair<std::int64_t>;
  static_assert(Semiring<S>);
  static_assert(std::is_same_v<S::a_type, pattern_t>);
  static_assert(std::is_same_v<S::x_type, pattern_t>);
  EXPECT_EQ(S::zero(), 0);
  EXPECT_EQ(S::mul(pattern_t{}, pattern_t{}), 1);
  EXPECT_EQ(S::add(S::add(S::zero(), S::mul({}, {})), S::mul({}, {})), 2);
}

// --- Golden values, seed 1 (13.15) ---------------------------------------

TEST(KernelsInputs, StreamSeeds) {
  EXPECT_EQ(derive_seed(1, "spmv/mask"), 0x3c06809187946575ULL);
  EXPECT_EQ(derive_seed(1, "spmv/x/plus-times"), 0x5f917dac78c7b036ULL);
  EXPECT_EQ(derive_seed(1, "spmv/x/plus-second"), 0x8a874dbadda845e9ULL);
  EXPECT_EQ(derive_seed(1, "spmv/x/min-second"), 0xeaf1a97adab2991bULL);
  EXPECT_EQ(derive_seed(1, "spmv/x/max-second-pair"), 0x3875b44711bffac1ULL);
  EXPECT_EQ(derive_seed(1, "spmv/x/max-weight-index"), 0x7109ff529b42b80dULL);
}

TEST(KernelsInputs, GoldenMask) {
  const auto mask = spmv_mask("random", 16, 1);
  const std::vector<mask_t> golden{1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0};
  EXPECT_EQ(mask, golden);
}

TEST(KernelsInputs, GoldenRealX) {
  const auto pt = spmv_x_words(semiring("plus-times"), 4, 1);
  ASSERT_EQ(pt.size(), 4U);
  EXPECT_EQ(from_words<double>(pt), (std::vector<double>{687, 914, -918, 800}));
  const auto ps = spmv_x_words(semiring("plus-second"), 4, 1);
  EXPECT_EQ(from_words<double>(ps), (std::vector<double>{493, 1013, -34, -525}));
}

TEST(KernelsInputs, GoldenIndexX) {
  const auto ms = spmv_x_words(semiring("min-second"), 4, 1);
  EXPECT_EQ(from_words<index_t>(ms),
            (std::vector<index_t>{1004531632, 905515392, 685943168, 962033829}));
  const auto mw = spmv_x_words(semiring("max-weight-index"), 4, 1);
  EXPECT_EQ(from_words<index_t>(mw),
            (std::vector<index_t>{-565992853, 401269786, 471497004, -1035115604}));
}

TEST(KernelsInputs, GoldenPairX) {
  using P = Pair<std::int64_t, index_t>;
  const auto words = spmv_x_words(semiring("max-second-pair"), 4, 1);
  ASSERT_EQ(words.size(), 8U);
  EXPECT_EQ(from_words<P>(words),
            (std::vector<P>{{6, 459103344}, {-4, 215131526}, {5, 50065960}, {6, 152329860}}));
}

// --- Ranges (13.15) -------------------------------------------------------

constexpr index_t many = 4096;

TEST(KernelsInputs, RealRangeHasNegativeIntegers) {
  for (const char* key : {"plus-times", "plus-second"}) {
    const auto x = from_words<double>(spmv_x_words(semiring(key), many, 7));
    const auto [lo, hi] = std::minmax_element(x.begin(), x.end());
    EXPECT_GE(*lo, -1024.0) << key;
    EXPECT_LE(*hi, 1023.0) << key;
    EXPECT_LT(*lo, 0.0) << key;
    EXPECT_GT(*hi, 0.0) << key;
    for (const double v : x) {
      EXPECT_EQ(v, static_cast<double>(static_cast<std::int64_t>(v))) << key;
    }
  }
}

TEST(KernelsInputs, IndexRangeIsWideAndSigned) {
  constexpr std::int64_t two30 = std::int64_t{1} << 30U;
  for (const char* key : {"min-second", "max-weight-index"}) {
    const auto words = spmv_x_words(semiring(key), many, 7);
    std::int64_t lo = 0;
    std::int64_t hi = 0;
    for (const std::uint64_t w : words) {
      lo = std::min(lo, as_int(w));
      hi = std::max(hi, as_int(w));
    }
    EXPECT_GE(lo, -two30) << key;
    EXPECT_LE(hi, two30 - 1) << key;
    // Beyond 16 bits in both directions (13.15).
    EXPECT_LT(lo, -(std::int64_t{1} << 16U)) << key;
    EXPECT_GT(hi, std::int64_t{1} << 16U) << key;
  }
}

TEST(KernelsInputs, PairRangeHasFrequentEqualFirstMembers) {
  using P = Pair<std::int64_t, index_t>;
  const auto x = from_words<P>(spmv_x_words(semiring("max-second-pair"), many, 7));
  std::array<int, 16> count{};
  bool negative_second = false;
  for (const P& p : x) {
    ASSERT_GE(p.first, -8);
    ASSERT_LE(p.first, 7);
    ++count[static_cast<std::size_t>(p.first + 8)];
    negative_second = negative_second || p.second < 0;
  }
  EXPECT_TRUE(negative_second);
  for (const int c : count) {
    EXPECT_GT(c, 0);
  }
}

TEST(KernelsInputs, ZeroColumnsAndRows) {
  EXPECT_TRUE(spmv_x_words(semiring("max-second-pair"), 0, 1).empty());
  EXPECT_TRUE(spmv_mask("random", 0, 1).empty());
  EXPECT_THROW(static_cast<void>(spmv_x_words(semiring("plus-times"), -1, 1)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(spmv_mask("random", -1, 1)), std::invalid_argument);
}

TEST(KernelsInputs, InputsDependOnTheSeed) {
  EXPECT_NE(spmv_x_words(semiring("plus-times"), 64, 1),
            spmv_x_words(semiring("plus-times"), 64, 2));
  EXPECT_NE(spmv_mask("random", 64, 1), spmv_mask("random", 64, 2));
  // A longer vector starts with the same values (no order of calls).
  const auto short_x = spmv_x_words(semiring("min-second"), 8, 3);
  const auto long_x = spmv_x_words(semiring("min-second"), 64, 3);
  EXPECT_TRUE(std::equal(short_x.begin(), short_x.end(), long_x.begin()));
}

// --- Masks (13.15, 13.20) -------------------------------------------------

TEST(KernelsInputs, MaskKinds) {
  EXPECT_TRUE(spmv_mask("none", 10, 1).empty());
  EXPECT_EQ(spmv_mask("zeros", 3, 1), (std::vector<mask_t>{0, 0, 0}));
  EXPECT_EQ(spmv_mask("ones", 3, 1), (std::vector<mask_t>{1, 1, 1}));
  EXPECT_THROW(static_cast<void>(spmv_mask("half", 3, 1)), std::invalid_argument);
}

TEST(KernelsInputs, RandomMaskIsAboutHalf) {
  const auto mask = spmv_mask("random", many, 5);
  const auto ones = std::count(mask.begin(), mask.end(), mask_t{1});
  EXPECT_GT(ones, many * 2 / 5);
  EXPECT_LT(ones, many * 3 / 5);
  EXPECT_EQ(checked_rows(many, mask), ones);
  EXPECT_EQ(checked_rows(many, {}), many);
}

TEST(KernelsInputs, ValuesMaskFollowsRandomWithValuesTwoTo255) {
  const auto random = spmv_mask("random", many, 9);
  const auto values = spmv_mask("values", many, 9);
  ASSERT_EQ(values.size(), random.size());
  bool large = false;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (random[i] == 0) {
      EXPECT_EQ(values[i], 0) << i;
    } else {
      EXPECT_GE(values[i], 2) << i;
      large = large || values[i] > 128;
    }
  }
  EXPECT_TRUE(large);
}

TEST(KernelsInputs, GraphRequest) {
  const GraphRequest request = spmv_graph_request(std::filesystem::path("g.mtx"), 7);
  EXPECT_EQ(request.direction, Direction::as_stored);
  EXPECT_EQ(request.weights, Weights::file_or_seed);
  EXPECT_EQ(request.seed, 7U);
  EXPECT_EQ(request.source.kind, SourceKind::file);
  EXPECT_EQ(request.source.file, std::filesystem::path("g.mtx"));
}

// --- The sentinel rule (13.17) ---------------------------------------------

TEST(KernelsSentinel, RealSentinelIsNoIntegerSum) {
  for (const char* key : {"plus-times", "plus-second"}) {
    const double s = as_real(semiring(key).prefill_words[0]);
    EXPECT_EQ(s, 0.5) << key;
    EXPECT_NE(s, static_cast<double>(static_cast<std::int64_t>(s))) << key;
    // add(sentinel, integer) is no integer either.
    EXPECT_NE(s + 17.0, static_cast<double>(static_cast<std::int64_t>(s + 17.0))) << key;
  }
}

TEST(KernelsSentinel, MinSecondSentinelIsBelowEachX) {
  const std::int64_t s = as_int(semiring("min-second").prefill_words[0]);
  EXPECT_EQ(s, std::numeric_limits<std::int32_t>::min());
  for (const std::uint64_t w : spmv_x_words(semiring("min-second"), many, 3)) {
    ASSERT_LT(s, as_int(w));
  }
  using S = MinSecond<index_t, 2147483647>;
  EXPECT_EQ(S::add(static_cast<index_t>(s), 5), static_cast<index_t>(s));
}

TEST(KernelsSentinel, MaxSecondPairSentinelIsAboveEachX) {
  using P = Pair<std::int64_t, index_t>;
  const auto& info = semiring("max-second-pair");
  const P s = ValueTraits<P>::read(info.prefill_words.data());
  EXPECT_EQ(s.first, std::numeric_limits<std::int64_t>::max());
  for (const P& x : from_words<P>(spmv_x_words(info, many, 3))) {
    ASSERT_TRUE(x < s);
    ASSERT_EQ(MaxSecond<P>::add(s, x), s);
  }
}

TEST(KernelsSentinel, MaxWeightIndexSentinelIsAboveEachWeight) {
  using P = Pair<double, index_t>;
  const auto& info = semiring("max-weight-index");
  const P s = ValueTraits<P>::read(info.prefill_words.data());
  EXPECT_EQ(s.first, 2048.5);
  EXPECT_GT(s.first, 1024.0);  // above each weight
  EXPECT_NE(s.first, static_cast<double>(static_cast<std::int64_t>(s.first)));
  EXPECT_EQ(MaxWeightIndex::add(s, P{1024.0, 2147483647}), s);
}

// --- Value words and the fingerprint (13.19) --------------------------------

TEST(KernelsValueWords, ZeroRuleAndSignExtension) {
  EXPECT_EQ(to_words<double>(std::vector<double>{-0.0, 0.0}), (std::vector<std::uint64_t>{0, 0}));
  EXPECT_EQ(to_words<index_t>(std::vector<index_t>{-1}),
            (std::vector<std::uint64_t>{0xFFFFFFFFFFFFFFFFULL}));
  using P = Pair<double, index_t>;
  EXPECT_EQ(to_words<P>(std::vector<P>{{-0.0, -2}}),
            (std::vector<std::uint64_t>{0, 0xFFFFFFFFFFFFFFFEULL}));
  const std::vector<P> round{{2.5, -7}, {-1024.0, 2147483647}};
  EXPECT_EQ(from_words<P>(to_words<P>(round)), round);
}

std::vector<FingerprintEntry> entries_of(std::span<const std::uint64_t> words, int w,
                                         std::span<const mask_t> mask) {
  std::vector<FingerprintEntry> entries;
  const std::size_t n = words.size() / static_cast<std::size_t>(w);
  for (std::size_t i = 0; i < n; ++i) {
    if (mask.empty() || mask[i] != 0) {
      entries.push_back(
          {static_cast<index_t>(i), 0, words.subspan(i * static_cast<std::size_t>(w), w)});
    }
  }
  return entries;
}

TEST(KernelsValueWords, GoldenFingerprintOfReals) {
  const auto words = to_words<double>(std::vector<double>{5, -0.0, 12});
  const Fingerprint fp = fingerprint(3, entries_of(words, 1, {}));
  EXPECT_EQ(fp.entries, 3);
  EXPECT_EQ(fp.blocks[0], 0x2159235fb1855133ULL);
  EXPECT_EQ(fp.blocks[21], 0xba29731836e8d267ULL);
  EXPECT_EQ(fp.blocks[42], 0x41d9591e48b02c2bULL);
  EXPECT_EQ(fp.blocks[63], 0x569991e18106e282ULL);
  const auto plus = to_words<double>(std::vector<double>{5, 0.0, 12});
  EXPECT_EQ(fingerprint(3, entries_of(plus, 1, {})), fp);

  const std::vector<mask_t> mask{1, 0, 1};
  const Fingerprint masked = fingerprint(3, entries_of(words, 1, mask));
  EXPECT_EQ(masked.entries, 2);
  EXPECT_EQ(masked.blocks[42], 0xba456125b4d3fe67ULL);
  EXPECT_EQ(masked.blocks[21], fp.blocks[21]);
  EXPECT_EQ(masked.blocks[63], fp.blocks[63]);
}

TEST(KernelsValueWords, GoldenFingerprintOfAPair) {
  using P = Pair<std::int64_t, index_t>;
  const auto words = to_words<P>(std::vector<P>{{-3, 7}});
  const Fingerprint fp = fingerprint(1, entries_of(words, 2, {}));
  EXPECT_EQ(fp.entries, 1);
  EXPECT_EQ(fp.blocks[63], 0x811b8b3b27107421ULL);
}

}  // namespace
}  // namespace sagmal::spmv
