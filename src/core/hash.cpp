#include "sagmal/core/internal/hash.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace sagmal {

Hash64& Hash64::add_bytes(std::string_view bytes) noexcept {
  constexpr std::size_t group = 8;
  for (std::size_t start = 0; start < bytes.size(); start += group) {
    std::uint64_t word = 0;
    const std::size_t end = start + group < bytes.size() ? start + group : bytes.size();
    for (std::size_t i = start; i < end; ++i) {
      const auto byte = static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i]));
      word |= byte << (8U * (i - start));
    }
    add(word);
  }
  add(static_cast<std::uint64_t>(bytes.size()));
  return *this;
}

std::uint64_t canonical_bits(double value) noexcept {
  if (value == 0.0) {
    return 0;  // 0.0 and -0.0 (docs/architecture.md, 11.5)
  }
  if (std::isnan(value)) {
    return 0x7FF8000000000000ULL;
  }
  // libstdc++ 10 has no std::bit_cast.
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

double double_of_bits(std::uint64_t bits) noexcept {
  double value = 0.0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint64_t hash_pair(std::uint64_t stream_seed, std::uint64_t a, std::uint64_t b) noexcept {
  return Hash64(hash_domain::pair).add(stream_seed).add(a).add(b).value();
}

}  // namespace sagmal
