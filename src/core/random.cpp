#include "sagmal/core/internal/random.hpp"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

std::uint64_t derive_seed(std::uint64_t seed, std::string_view stream) noexcept {
  return Hash64(hash_domain::seed).add(seed).add_bytes(stream).value();
}

std::uint64_t Rng::below(std::uint64_t bound) {
  if (bound == 0) {
    throw std::invalid_argument("Rng::below: the bound must be larger than 0");
  }
  // The draws below `threshold` would make the result not uniform. The
  // threshold is 2^64 mod bound.
  const std::uint64_t threshold = (0 - bound) % bound;
  std::uint64_t r = next();
  while (r < threshold) {
    r = next();
  }
  return r % bound;
}

std::vector<index_t> random_permutation(index_t n, Rng& rng) {
  if (n < 0) {
    throw std::invalid_argument("random_permutation: n must not be negative");
  }
  std::vector<index_t> p(static_cast<std::size_t>(n));
  std::iota(p.begin(), p.end(), index_t{0});
  for (std::size_t i = p.size(); i > 1; --i) {
    const auto j = static_cast<std::size_t>(rng.below(static_cast<std::uint64_t>(i)));
    std::swap(p[i - 1], p[j]);
  }
  return p;
}

}  // namespace sagmal
