// The fingerprint of a result: 64 block hashes over the value words of the
// checked entries (docs/architecture.md, 13.19). The check and the tool that
// makes the reference data call the same function. It hashes values that it
// gets and contains no kernel (ADR-008, point 1).

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// The version of the encoding of 13.19. The first word of each block hash
// after the domain.
inline constexpr std::uint64_t fingerprint_encoding = 1;

// One checked entry. K1 has the column 0 (13.19).
struct FingerprintEntry {
  index_t row;
  index_t col;
  std::span<const std::uint64_t> words;  // the value words of 13.19
};

// The fingerprint of a result with `rows` rows. The entries come sorted by
// row, then by column, with no pair two times. std::invalid_argument: rows
// < 0, a row outside 0 .. rows-1, a column below 0, or entries out of order.
// It calls FingerprintBuilder.
[[nodiscard]] Fingerprint fingerprint(index_t rows, std::span<const FingerprintEntry> entries);

// The fingerprint of 13.19, one entry at a time (architecture 15.3.3). It
// needs no list of all entries, so the check of a large K2 result holds only
// the value words. The rules and messages are those of fingerprint().
class FingerprintBuilder {
 public:
  // std::invalid_argument for rows < 0.
  explicit FingerprintBuilder(index_t rows);

  // Adds the next entry. std::invalid_argument: a row outside 0 .. rows-1, a
  // negative column, or an entry that is not after the entry before it (by
  // row, then by column); std::logic_error after finish().
  void add(index_t row, index_t col, std::span<const std::uint64_t> words);

  // The fingerprint of the added entries. Call it once; std::logic_error for
  // a second call.
  [[nodiscard]] Fingerprint finish();

 private:
  void close_blocks_before(index_t row);

  index_t rows_;
  std::size_t block_ = 0;  // the block of hash_
  index_t end_ = 0;        // the first row after block_
  Hash64 hash_;            // the hash of block_ so far
  Fingerprint result_;
  offset_t added_ = 0;
  index_t last_row_ = 0;
  index_t last_col_ = 0;
  bool finished_ = false;
};

// lo(b) of 13.19: the first row of block b, for b = 0 .. 64. Block b has the
// rows lo(b) .. lo(b+1)-1. std::invalid_argument: rows < 0 or b > 64.
[[nodiscard]] index_t fingerprint_block_begin(index_t rows, std::size_t block);

// The block of a row. std::invalid_argument: rows < 0 or the row is
// outside 0 .. rows-1.
[[nodiscard]] std::size_t fingerprint_block_of(index_t rows, index_t row);

}  // namespace sagmal
