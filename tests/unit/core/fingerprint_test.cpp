// Tests of the fingerprint with the golden values of docs/architecture.md,
// 13.19, and of FingerprintBuilder with the K2 golden values of 15.3.3.

#include "sagmal/core/internal/fingerprint.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/types.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

// The entries of a K1 result: one word for each row with mask not 0
// (each row without a mask), column 0 (13.19).
std::vector<FingerprintEntry> k1_entries(const std::vector<std::uint64_t>& words,
                                         const std::vector<mask_t>& mask) {
  std::vector<FingerprintEntry> entries;
  for (std::size_t i = 0; i < words.size(); ++i) {
    if (mask.empty() || mask[i] != 0) {
      entries.push_back(FingerprintEntry{static_cast<index_t>(i), 0,
                                         std::span<const std::uint64_t>(&words[i], 1)});
    }
  }
  return entries;
}

std::uint64_t empty_block(std::size_t block) {
  return Hash64(hash_domain::fingerprint).add(1).add(block).value();
}

TEST(Fingerprint, GoldenEmptyBlock) {
  EXPECT_EQ(empty_block(0), 0x2159235fb1855133ULL);
  const Fingerprint none = fingerprint(3, {});
  EXPECT_EQ(none.entries, 0);
  for (std::size_t b = 0; b < fingerprint_blocks; ++b) {
    EXPECT_EQ(none.blocks.at(b), empty_block(b)) << b;
  }
}

TEST(Fingerprint, GoldenThreeRows) {
  const std::vector<std::uint64_t> words{canonical_bits(5.0), canonical_bits(-0.0),
                                         canonical_bits(12.0)};
  const Fingerprint result = fingerprint(3, k1_entries(words, {}));
  EXPECT_EQ(result.entries, 3);
  EXPECT_EQ(result.blocks.at(21), 0xba29731836e8d267ULL);
  EXPECT_EQ(result.blocks.at(42), 0x41d9591e48b02c2bULL);
  EXPECT_EQ(result.blocks.at(63), 0x569991e18106e282ULL);
  for (std::size_t b = 0; b < fingerprint_blocks; ++b) {
    if (b != 21 && b != 42 && b != 63) {
      EXPECT_EQ(result.blocks.at(b), empty_block(b)) << b;
    }
  }
  // The zero rule (11.5): +0.0 gives the same blocks.
  const std::vector<std::uint64_t> positive{canonical_bits(5.0), canonical_bits(0.0),
                                            canonical_bits(12.0)};
  EXPECT_EQ(fingerprint(3, k1_entries(positive, {})), result);
}

TEST(Fingerprint, GoldenMask) {
  const std::vector<std::uint64_t> words{canonical_bits(5.0), canonical_bits(-0.0),
                                         canonical_bits(12.0)};
  const Fingerprint all = fingerprint(3, k1_entries(words, {}));
  const Fingerprint masked = fingerprint(3, k1_entries(words, {1, 0, 1}));
  EXPECT_EQ(masked.entries, 2);
  EXPECT_EQ(masked.blocks.at(42), 0xba456125b4d3fe67ULL);
  EXPECT_EQ(masked.blocks.at(42), empty_block(42));
  EXPECT_EQ(masked.blocks.at(21), all.blocks.at(21));
  EXPECT_EQ(masked.blocks.at(63), all.blocks.at(63));
  // A mask value 2 to 255 is "in the mask" like 1.
  EXPECT_EQ(fingerprint(3, k1_entries(words, {7, 0, 255})), masked);
}

TEST(Fingerprint, GoldenPairOfIntegers) {
  const std::array<std::uint64_t, 2> pair{static_cast<std::uint64_t>(std::int64_t{-3}), 7};
  const std::array<FingerprintEntry, 1> entries{FingerprintEntry{0, 0, pair}};
  const Fingerprint result = fingerprint(1, entries);
  EXPECT_EQ(result.entries, 1);
  EXPECT_EQ(result.blocks.at(63), 0x811b8b3b27107421ULL);
}

TEST(Fingerprint, OneChangedWordChangesOneBlock) {
  std::vector<std::uint64_t> words(1000);
  for (std::size_t i = 0; i < words.size(); ++i) {
    words[i] = canonical_bits(static_cast<double>(i));
  }
  const Fingerprint before = fingerprint(1000, k1_entries(words, {}));
  words[500] = canonical_bits(-1.0);
  const Fingerprint after = fingerprint(1000, k1_entries(words, {}));
  const std::size_t changed = fingerprint_block_of(1000, 500);
  for (std::size_t b = 0; b < fingerprint_blocks; ++b) {
    if (b == changed) {
      EXPECT_NE(after.blocks.at(b), before.blocks.at(b));
    } else {
      EXPECT_EQ(after.blocks.at(b), before.blocks.at(b)) << b;
    }
  }
}

TEST(Fingerprint, BlockBorders) {
  for (const index_t rows : {0, 1, 63, 64, 65, 1000, 2147483647}) {
    SCOPED_TRACE("rows=" + std::to_string(rows));
    EXPECT_EQ(fingerprint_block_begin(rows, 0), 0);
    EXPECT_EQ(fingerprint_block_begin(rows, 64), rows);
    for (std::size_t b = 0; b < fingerprint_blocks; ++b) {
      const index_t lo = fingerprint_block_begin(rows, b);
      const index_t hi = fingerprint_block_begin(rows, b + 1);
      EXPECT_LE(lo, hi);
      EXPECT_EQ(lo, static_cast<index_t>(static_cast<std::int64_t>(b) * rows / 64));
      if (rows <= 1000) {
        for (index_t row = lo; row < hi; ++row) {
          EXPECT_EQ(fingerprint_block_of(rows, row), b);
        }
      } else if (lo < hi) {
        EXPECT_EQ(fingerprint_block_of(rows, lo), b);
        EXPECT_EQ(fingerprint_block_of(rows, hi - 1), b);
      }
    }
  }
  // rows < 64: the rows are in the upper blocks.
  EXPECT_EQ(fingerprint_block_of(1, 0), 63U);
  EXPECT_EQ(fingerprint_block_of(64, 0), 0U);
  EXPECT_EQ(fingerprint_block_of(65, 64), 63U);
}

TEST(Fingerprint, RefusesBadEntries) {
  const std::array<std::uint64_t, 1> word{1};
  const std::array<FingerprintEntry, 2> unsorted{FingerprintEntry{2, 0, word},
                                                 FingerprintEntry{1, 0, word}};
  EXPECT_THROW(static_cast<void>(fingerprint(3, unsorted)), std::invalid_argument);
  const std::array<FingerprintEntry, 2> twice{FingerprintEntry{1, 4, word},
                                              FingerprintEntry{1, 4, word}};
  EXPECT_THROW(static_cast<void>(fingerprint(3, twice)), std::invalid_argument);
  const std::array<FingerprintEntry, 2> columns_down{FingerprintEntry{1, 4, word},
                                                     FingerprintEntry{1, 3, word}};
  EXPECT_THROW(static_cast<void>(fingerprint(3, columns_down)), std::invalid_argument);
  const std::array<FingerprintEntry, 1> outside{FingerprintEntry{3, 0, word}};
  EXPECT_THROW(static_cast<void>(fingerprint(3, outside)), std::invalid_argument);
  const std::array<FingerprintEntry, 1> negative_row{FingerprintEntry{-1, 0, word}};
  EXPECT_THROW(static_cast<void>(fingerprint(3, negative_row)), std::invalid_argument);
  const std::array<FingerprintEntry, 1> negative_col{FingerprintEntry{0, -1, word}};
  EXPECT_THROW(static_cast<void>(fingerprint(3, negative_col)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(fingerprint(-1, {})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(fingerprint_block_begin(3, 65)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(fingerprint_block_of(3, 3)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(fingerprint_block_of(0, 0)), std::invalid_argument);
}

TEST(Fingerprint, ColumnsAreHashed) {
  // K2 uses real columns (13.19): the same value in another column gives
  // another block.
  const std::array<std::uint64_t, 1> word{9};
  const std::array<FingerprintEntry, 1> a{FingerprintEntry{0, 1, word}};
  const std::array<FingerprintEntry, 1> b{FingerprintEntry{0, 2, word}};
  EXPECT_NE(fingerprint(1, a), fingerprint(1, b));
}

// An entry with one value word.
struct WordEntry {
  index_t row;
  index_t col;
  std::uint64_t word;
};

// The fingerprint of the entries through the builder, one entry at a time.
Fingerprint built(index_t rows, const std::vector<WordEntry>& entries) {
  FingerprintBuilder builder(rows);
  for (const WordEntry& entry : entries) {
    builder.add(entry.row, entry.col, std::span<const std::uint64_t>(&entry.word, 1));
  }
  return builder.finish();
}

// The same entries as a list for fingerprint().
Fingerprint listed(index_t rows, const std::vector<WordEntry>& entries) {
  std::vector<FingerprintEntry> list;
  list.reserve(entries.size());
  for (const WordEntry& entry : entries) {
    list.push_back(
        FingerprintEntry{entry.row, entry.col, std::span<const std::uint64_t>(&entry.word, 1)});
  }
  return fingerprint(rows, list);
}

// The masked result on the triangle of 12.6 (row_ptr {0,2,4,6}, col_idx
// {1,2,0,2,0,1}) with the values {5, z, 12, 1, 2, 3} (15.3.3).
std::vector<WordEntry> triangle_result(double z) {
  return {{0, 1, canonical_bits(5.0)}, {0, 2, canonical_bits(z)},   {1, 0, canonical_bits(12.0)},
          {1, 2, canonical_bits(1.0)}, {2, 0, canonical_bits(2.0)}, {2, 1, canonical_bits(3.0)}};
}

// The builder gives the golden values of 13.19 (one word and two words).
TEST(FingerprintBuilder, EqualsTheGoldenValuesOfTheList) {
  const std::vector<WordEntry> three{
      {0, 0, canonical_bits(5.0)}, {1, 0, canonical_bits(-0.0)}, {2, 0, canonical_bits(12.0)}};
  const Fingerprint result = built(3, three);
  EXPECT_EQ(result.entries, 3);
  EXPECT_EQ(result.blocks.at(21), 0xba29731836e8d267ULL);
  EXPECT_EQ(result.blocks.at(42), 0x41d9591e48b02c2bULL);
  EXPECT_EQ(result.blocks.at(63), 0x569991e18106e282ULL);
  EXPECT_EQ(result, listed(3, three));

  const std::array<std::uint64_t, 2> pair{static_cast<std::uint64_t>(std::int64_t{-3}), 7};
  FingerprintBuilder builder(1);
  builder.add(0, 0, pair);
  EXPECT_EQ(builder.finish().blocks.at(63), 0x811b8b3b27107421ULL);
}

TEST(FingerprintBuilder, NoEntryGivesTheEmptyBlocks) {
  for (const index_t rows : {0, 1, 3, 100}) {
    SCOPED_TRACE("rows=" + std::to_string(rows));
    const Fingerprint none = built(rows, {});
    EXPECT_EQ(none.entries, 0);
    for (std::size_t b = 0; b < fingerprint_blocks; ++b) {
      EXPECT_EQ(none.blocks.at(b), empty_block(b)) << b;
    }
  }
}

// The masked K2 golden value of 15.3.3 (Python model of 13.15): -0.0 and
// +0.0 give the same blocks (11.5).
TEST(FingerprintBuilder, GoldenMaskedTriangle) {
  const Fingerprint result = built(3, triangle_result(-0.0));
  EXPECT_EQ(result.entries, 6);
  EXPECT_EQ(result.blocks.at(21), 0x78ee8ab6cea44f69ULL);
  EXPECT_EQ(result.blocks.at(42), 0x7c6aacfdb9094e56ULL);
  EXPECT_EQ(result.blocks.at(63), 0x8acb946c9d791ea3ULL);
  for (std::size_t b = 0; b < fingerprint_blocks; ++b) {
    if (b != 21 && b != 42 && b != 63) {
      EXPECT_EQ(result.blocks.at(b), empty_block(b)) << b;
    }
  }
  EXPECT_EQ(built(3, triangle_result(0.0)), result);
  EXPECT_EQ(listed(3, triangle_result(-0.0)), result);
}

// The CSR K2 golden value of 15.3.3: a 2 x 3 result with the sorted rows
// {(0,0) -1.5, (0,2) 7}, {(1,1) 0.25}.
TEST(FingerprintBuilder, GoldenCsrResult) {
  const std::vector<WordEntry> sorted{
      {0, 0, canonical_bits(-1.5)}, {0, 2, canonical_bits(7.0)}, {1, 1, canonical_bits(0.25)}};
  const Fingerprint result = built(2, sorted);
  EXPECT_EQ(result.entries, 3);
  EXPECT_EQ(result.blocks.at(31), 0x3f0bf0df0cfc0decULL);
  EXPECT_EQ(result.blocks.at(63), 0x706481581f5de5ccULL);
  EXPECT_EQ(result, listed(2, sorted));
}

// The order and range rules of fingerprint(), entry by entry.
TEST(FingerprintBuilder, RefusesBadEntries) {
  const std::array<std::uint64_t, 1> word{1};
  const auto refused = [&](index_t rows, const std::vector<std::array<index_t, 2>>& entries) {
    FingerprintBuilder builder(rows);
    try {
      for (const auto& entry : entries) {
        builder.add(entry[0], entry[1], word);
      }
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  EXPECT_TRUE(refused(3, {{2, 0}, {1, 0}}));  // rows down
  EXPECT_TRUE(refused(3, {{1, 4}, {1, 4}}));  // a pair two times
  EXPECT_TRUE(refused(3, {{1, 4}, {1, 3}}));  // columns down
  EXPECT_TRUE(refused(3, {{3, 0}}));          // a row outside
  EXPECT_TRUE(refused(0, {{0, 0}}));          // no rows
  EXPECT_TRUE(refused(3, {{-1, 0}}));
  EXPECT_TRUE(refused(3, {{0, -1}}));
  EXPECT_FALSE(refused(3, {{0, 4}, {1, 0}, {1, 9}, {2, 2}}));
  EXPECT_THROW(FingerprintBuilder(-1), std::invalid_argument);
}

TEST(FingerprintBuilder, RefusesACallAfterFinish) {
  const std::array<std::uint64_t, 1> word{1};
  FingerprintBuilder builder(2);
  builder.add(0, 0, word);
  static_cast<void>(builder.finish());
  EXPECT_THROW(builder.add(1, 0, word), std::logic_error);
  EXPECT_THROW(static_cast<void>(builder.finish()), std::logic_error);
}

// Random sorted entry lists (rules/layer-1/test-discipline.md, "Randomized
// Tests"): the builder equals fingerprint().
TEST(FingerprintBuilder, PropertyEqualsTheList) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    const auto rows = static_cast<index_t>(rng.below(200));
    std::vector<WordEntry> entries;
    for (index_t row = 0; row < rows; ++row) {
      index_t col = -1;
      const std::uint64_t count = rng.below(4);
      for (std::uint64_t k = 0; k < count; ++k) {
        col += 1 + static_cast<index_t>(rng.below(50));
        entries.push_back(WordEntry{row, col, rng.next()});
      }
    }
    const Fingerprint result = built(rows, entries);
    EXPECT_EQ(result.entries, static_cast<offset_t>(entries.size()));
    EXPECT_EQ(result, listed(rows, entries));
  }
}

}  // namespace
}  // namespace sagmal
