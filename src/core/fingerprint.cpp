// The fingerprint of a result (docs/architecture.md, 13.19).

#include "sagmal/core/internal/fingerprint.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

namespace {

void check_rows(index_t rows) {
  if (rows < 0) {
    throw std::invalid_argument("fingerprint: " + std::to_string(rows) + " rows");
  }
}

index_t valid_rows(index_t rows) {
  check_rows(rows);
  return rows;
}

// lo(b) = floor(b * rows / 64), in int64.
index_t block_begin(index_t rows, std::size_t block) noexcept {
  const auto product = static_cast<std::int64_t>(block) * static_cast<std::int64_t>(rows);
  return static_cast<index_t>(product / static_cast<std::int64_t>(fingerprint_blocks));
}

Hash64 empty_block(std::size_t block) noexcept {
  Hash64 hash(hash_domain::fingerprint);
  hash.add(fingerprint_encoding).add(static_cast<std::uint64_t>(block));
  return hash;
}

}  // namespace

index_t fingerprint_block_begin(index_t rows, std::size_t block) {
  check_rows(rows);
  if (block > fingerprint_blocks) {
    throw std::invalid_argument("fingerprint: block " + std::to_string(block) + " of " +
                                std::to_string(fingerprint_blocks));
  }
  return block_begin(rows, block);
}

std::size_t fingerprint_block_of(index_t rows, index_t row) {
  check_rows(rows);
  if (row < 0 || row >= rows) {
    throw std::invalid_argument("fingerprint: row " + std::to_string(row) + " is outside 0.." +
                                std::to_string(static_cast<std::int64_t>(rows) - 1));
  }
  // The largest b with lo(b) <= row. lo(b) <= row exactly when
  // b * rows < (row + 1) * 64, so b = ceil((row + 1) * 64 / rows) - 1.
  const auto blocks = static_cast<std::int64_t>(fingerprint_blocks);
  const std::int64_t numerator = (static_cast<std::int64_t>(row) + 1) * blocks;
  const std::int64_t ceiling = (numerator + rows - 1) / rows;
  return static_cast<std::size_t>(ceiling - 1);
}

Fingerprint fingerprint(index_t rows, std::span<const FingerprintEntry> entries) {
  FingerprintBuilder builder(rows);
  for (const FingerprintEntry& entry : entries) {
    builder.add(entry.row, entry.col, entry.words);
  }
  return builder.finish();
}

// The builder checks each entry when it comes, in the order of the checks of
// the block loop of 13.19: a row at or after `rows` first (that loop never
// reaches such an entry), then a negative row or column, then the order.
FingerprintBuilder::FingerprintBuilder(index_t rows)
    : rows_(valid_rows(rows)), end_(block_begin(rows, 1)), hash_(empty_block(0)) {}

void FingerprintBuilder::add(index_t row, index_t col, std::span<const std::uint64_t> words) {
  if (finished_) {
    throw std::logic_error("FingerprintBuilder::add after finish");
  }
  // The text is built only for an error: add runs once for each entry.
  const auto entry = [this] { return "fingerprint: entry " + std::to_string(added_); };
  if (row >= rows_) {
    throw std::invalid_argument(entry() + " has the row " + std::to_string(row) + ", outside 0.." +
                                std::to_string(static_cast<std::int64_t>(rows_) - 1));
  }
  if (row < 0 || col < 0) {
    throw std::invalid_argument(entry() + " has a negative row or column");
  }
  if (added_ > 0 && (row < last_row_ || (row == last_row_ && col <= last_col_))) {
    throw std::invalid_argument(entry() +
                                " is not after the entry before it (sorted by row, then by "
                                "column)");
  }
  close_blocks_before(row);
  hash_.add(static_cast<std::uint64_t>(row)).add(static_cast<std::uint64_t>(col));
  for (const std::uint64_t word : words) {
    hash_.add(word);
  }
  ++added_;
  last_row_ = row;
  last_col_ = col;
}

Fingerprint FingerprintBuilder::finish() {
  if (finished_) {
    throw std::logic_error("FingerprintBuilder::finish called two times");
  }
  finished_ = true;
  close_blocks_before(rows_);
  result_.blocks.at(block_) = hash_.value();
  for (std::size_t block = block_ + 1; block < fingerprint_blocks; ++block) {
    result_.blocks.at(block) = empty_block(block).value();
  }
  result_.entries = added_;
  return result_;
}

// Stores the hash of each block that ends at or before `row` and starts the
// next one. The last block ends at rows_, so a row below rows_ stops the loop
// in it.
void FingerprintBuilder::close_blocks_before(index_t row) {
  while (row >= end_ && block_ + 1 < fingerprint_blocks) {
    result_.blocks.at(block_) = hash_.value();
    ++block_;
    hash_ = empty_block(block_);
    end_ = block_begin(rows_, block_ + 1);
  }
}

}  // namespace sagmal
