// The inputs of the K1 cases from the seed (docs/architecture.md, 13.15 and
// 13.20). Each value depends only on the seed, the stream and the index.

#include "sagmal/kernels/internal/spmv_inputs.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal::spmv {

namespace {

constexpr std::int64_t two_pow_30 = std::int64_t{1} << 30U;

std::uint64_t word_of(std::int64_t v) noexcept { return static_cast<std::uint64_t>(v); }

// The hash h(i, c) as an index of the stream.
std::uint64_t h(std::uint64_t stream_seed, index_t i, std::uint64_t c) noexcept {
  return hash_pair(stream_seed, static_cast<std::uint64_t>(i), c);
}

}  // namespace

std::vector<mask_t> spmv_mask(std::string_view mask_key, index_t rows, std::uint64_t seed) {
  if (rows < 0) {
    throw std::invalid_argument("spmv_mask: rows " + text::format_int(rows) + " is negative");
  }
  const auto n = static_cast<std::size_t>(rows);
  if (mask_key == "none") {
    return {};
  }
  if (mask_key == "zeros") {
    return std::vector<mask_t>(n, mask_t{0});
  }
  if (mask_key == "ones") {
    return std::vector<mask_t>(n, mask_t{1});
  }
  const bool values = mask_key == "values";
  if (!values && mask_key != "random") {
    throw std::invalid_argument("spmv_mask: unknown mask " + text::quoted(mask_key));
  }
  const std::uint64_t sm = derive_seed(seed, stream::spmv_mask);
  std::vector<mask_t> mask(n);
  for (index_t i = 0; i < rows; ++i) {
    const std::uint64_t bit = h(sm, i, 0) >> 63U;
    std::uint64_t value = bit;
    if (values && bit != 0) {
      value = 2 + ((h(sm, i, 1) >> 56U) % 254);
    }
    mask[static_cast<std::size_t>(i)] = static_cast<mask_t>(value);
  }
  return mask;
}

std::vector<std::uint64_t> spmv_x_words(const TestSemiringInfo& semiring, index_t cols,
                                        std::uint64_t seed) {
  if (cols < 0) {
    throw std::invalid_argument("spmv_x_words: cols " + text::format_int(cols) + " is negative");
  }
  const std::uint64_t sx =
      derive_seed(seed, std::string(stream::spmv_x_prefix) + std::string(semiring.key));
  const auto n = static_cast<std::size_t>(cols);
  const bool pair = x_kind_of(semiring) == VectorKind::int_int;
  std::vector<std::uint64_t> words(pair ? 2 * n : n);
  for (index_t j = 0; j < cols; ++j) {
    const auto k = static_cast<std::size_t>(j);
    switch (x_kind_of(semiring)) {
      case VectorKind::real: {  // plus-times, plus-second: [-1024, 1023]
        const auto x = static_cast<std::int64_t>(h(sx, j, 0) >> 53U) - 1024;
        words[k] = canonical_bits(static_cast<double>(x));
        break;
      }
      case VectorKind::int_int: {  // max-second-pair: first in [-8, 7]
        const auto first = static_cast<std::int64_t>(h(sx, j, 0) >> 60U) - 8;
        const auto second = static_cast<std::int64_t>(h(sx, j, 1) >> 33U) - two_pow_30;
        words[2 * k] = word_of(first);
        words[(2 * k) + 1] = word_of(second);
        break;
      }
      default: {  // min-second, max-weight-index: [-2^30, 2^30 - 1]
        const auto x = static_cast<std::int64_t>(h(sx, j, 0) >> 33U) - two_pow_30;
        words[k] = word_of(x);
        break;
      }
    }
  }
  return words;
}

offset_t checked_rows(index_t rows, std::span<const mask_t> mask) noexcept {
  if (mask.empty()) {
    return rows;
  }
  offset_t count = 0;
  for (const mask_t m : mask) {
    count += m != 0 ? 1 : 0;
  }
  return count;
}

}  // namespace sagmal::spmv
