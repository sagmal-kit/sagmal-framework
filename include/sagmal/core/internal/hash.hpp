// The hash of the framework: a word hash with the SplitMix64 finalizer. It
// gives the same values with each compiler and standard library.

#pragma once

#include <cstdint>
#include <string_view>

namespace sagmal {

inline constexpr std::uint64_t golden_gamma = 0x9E3779B97F4A7C15ULL;

// The SplitMix64 finalizer.
[[nodiscard]] constexpr std::uint64_t mix64(std::uint64_t z) noexcept {
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

// The domains of the hashes: 8 ASCII bytes read as a little-endian number.
namespace hash_domain {
inline constexpr std::uint64_t graph = 0x485052472D4D4753ULL;  // "SGM-GRPH"
inline constexpr std::uint64_t seed = 0x444545532D4D4753ULL;   // "SGM-SEED"
inline constexpr std::uint64_t pair = 0x524941502D4D4753ULL;   // "SGM-PAIR"
// docs/architecture.md, 13.19
inline constexpr std::uint64_t fingerprint = 0x545250462D4D4753ULL;  // "SGM-FPRT"
}  // namespace hash_domain

// A hash over a sequence of 64-bit words.
class Hash64 {
 public:
  constexpr explicit Hash64(std::uint64_t domain) noexcept : state_(mix64(domain ^ golden_gamma)) {}

  constexpr Hash64& add(std::uint64_t word) noexcept {
    state_ = mix64((state_ ^ word) + golden_gamma);
    ++count_;
    return *this;
  }

  // Adds the bytes in groups of 8 (little-endian, the last group padded
  // with zero bytes), then the number of bytes.
  Hash64& add_bytes(std::string_view bytes) noexcept;

  [[nodiscard]] constexpr std::uint64_t value() const noexcept { return mix64(state_ ^ count_); }

 private:
  std::uint64_t state_;
  std::uint64_t count_ = 0;
};

// The bits of a double. 0.0 and -0.0 give 0. Each NaN gives
// 0x7FF8000000000000.
[[nodiscard]] std::uint64_t canonical_bits(double value) noexcept;

// The double with these bits: the inverse of canonical_bits for each value
// that is not -0.0 and not a NaN.
[[nodiscard]] double double_of_bits(std::uint64_t bits) noexcept;

// The hash of an ordered pair in a stream: no state, so the result does not
// depend on the order of the calls.
[[nodiscard]] std::uint64_t hash_pair(std::uint64_t stream_seed, std::uint64_t a,
                                      std::uint64_t b) noexcept;

}  // namespace sagmal
