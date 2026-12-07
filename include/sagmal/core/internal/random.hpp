// Named random streams and the random number generator of the framework
// (SplitMix64). All randomness comes from the one seed of the run.

#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// The seed of the named stream `stream` of the run seed `seed`.
[[nodiscard]] std::uint64_t derive_seed(std::uint64_t seed, std::string_view stream) noexcept;

// SplitMix64: the same numbers with each standard library.
class Rng {
 public:
  constexpr explicit Rng(std::uint64_t state) noexcept : state_(state) {}

  [[nodiscard]] constexpr std::uint64_t next() noexcept {
    state_ += golden_gamma;
    return mix64(state_);
  }

  // Uniform in [0, bound). std::invalid_argument for bound 0.
  [[nodiscard]] std::uint64_t below(std::uint64_t bound);

 private:
  std::uint64_t state_;
};

// A uniform random permutation of 0 .. n-1. std::invalid_argument for n < 0.
[[nodiscard]] std::vector<index_t> random_permutation(index_t n, Rng& rng);

// All stream names in one place. Later steps add their names here.
namespace stream {
inline constexpr std::string_view weights = "weights";
inline constexpr std::string_view generator_prefix = "generator/";  // + generator name
inline constexpr std::string_view permute = "generator/permute";
// The inputs of the kernel K1 (docs/architecture.md, 13.15).
inline constexpr std::string_view spmv_mask = "spmv/mask";
inline constexpr std::string_view spmv_x_prefix = "spmv/x/";  // + p_semiring
// The random masks of the small K2 cases (docs/architecture.md, 15.6.1). The
// name "spgemm/sample" is reserved for a tool of the course staff (the rows
// that its check samples), so that no stream name is used twice (13.15).
inline constexpr std::string_view spgemm_mask = "spgemm/mask";
}  // namespace stream

}  // namespace sagmal
