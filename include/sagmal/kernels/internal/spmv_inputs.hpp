// The inputs of the K1 cases from the seed (docs/architecture.md, 13.15 and
// 13.20) and the prefill of y (13.17). The worker and the tool that makes the
// reference data call the same functions. No Kokkos.

#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/internal/kernel_inputs.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"

namespace sagmal::spmv {

// GraphRequest{source, Direction::as_stored, Weights::file_or_seed, seed}
// (13.15): the shared kernels::graph_request (architecture 15.1.3, DC9.1-8).
[[nodiscard]] inline GraphRequest spmv_graph_request(const GraphSource& source,
                                                     std::uint64_t seed) {
  return kernels::graph_request(source, seed);
}

// The mask of the key for `rows` rows (13.15, 13.20): empty for "none";
// "random": hash_pair(sm, i, 0) >> 63; "zeros": all 0; "ones": all 1;
// "values": 0 where "random" is 0, else 2 + (hash_pair(sm, i, 1) >> 56) % 254.
// sm = derive_seed(seed, "spmv/mask"). std::invalid_argument for another key
// or rows < 0.
[[nodiscard]] std::vector<mask_t> spmv_mask(std::string_view mask_key, index_t rows,
                                            std::uint64_t seed);

// The value words of x for `cols` columns (13.15, 13.19), x_kind_of(semiring)
// words for each value. std::invalid_argument for cols < 0.
[[nodiscard]] std::vector<std::uint64_t> spmv_x_words(const TestSemiringInfo& semiring,
                                                      index_t cols, std::uint64_t seed);

// The number of rows that the check compares: the rows with mask != 0, or
// all rows without a mask (13.18, 13.19).
[[nodiscard]] offset_t checked_rows(index_t rows, std::span<const mask_t> mask) noexcept;

}  // namespace sagmal::spmv
