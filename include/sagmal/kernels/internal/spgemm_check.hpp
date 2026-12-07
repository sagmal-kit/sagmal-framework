// The check of one K2 run (docs/architecture.md, 15.3.3, 15.3.6 and 15.4):
// the properties T, K2.1, K2.2 and K2.3, the sort of the rows, and the
// fingerprints of a result. It works on value words (13.19), so it needs no
// semiring type and no Kokkos (section 3, rule 2). The check and the tool
// that makes the reference data call the same fingerprint functions; they
// hash values that they get and contain no kernel (ADR-008, point 1).

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"

namespace sagmal::spgemm {

// A result without a mask, as value words (13.19).
struct CsrWords {
  index_t rows = 0, cols = 0;
  std::vector<offset_t> row_ptr;     // moved from the CsrResult
  std::vector<index_t> col_idx;      // moved from the CsrResult
  std::vector<std::uint64_t> words;  // one word for each value
};

// The name of the part (15.3.4): the first word of its records in the
// reference data, and the name of PartInfo.
inline constexpr std::string_view part_name = "spgemm";

// The value of the record "spgemm input-rule" (15.3.4).
inline constexpr std::int64_t input_rule = 1;

// The key of the record "spgemm masked-products" (15.3.4, DC9.1-1).
inline constexpr std::string_view masked_products_key = "masked-products";

enum class Structure : std::uint8_t { not_checked, broken, sorted };  // set by check_unmasked

struct MaskedRun {
  CsrView<pattern_t> mask;
  std::span<const std::uint64_t> words;  // one word for each entry of the mask
  std::int64_t kernel_calls;
};

struct UnmaskedRun {
  index_t rows, cols;  // the size of A times B
  CsrWords* result;
  std::int64_t kernel_calls;
  Structure structure = Structure::not_checked;
};

// T and K2.3, in this order (15.4.2).
[[nodiscard]] Verdict check_masked(const TestSemiringInfo& semiring, const MaskedRun& run,
                                   const kernels::Expected& expected,
                                   const kernels::CaseLabel& label);

// T, K2.1, sort_rows, K2.2 and K2.3, in this order (15.4.2). It sets
// run.structure whatever T gives: sorted if K2.1 holds (then the rows are
// sorted in place), else broken (15.4.1).
[[nodiscard]] Verdict check_unmasked(const TestSemiringInfo& semiring, UnmaskedRun& run,
                                     const kernels::Expected& expected,
                                     const kernels::CaseLabel& label);

// Sorts the columns of each row with their words, in place (15.4.4).
// Precondition: K2.1 holds.
void sort_rows(CsrWords& result);

// The fingerprint of a result with a mask: each entry k of the mask in CSR
// order with words[k] (15.3.3).
[[nodiscard]] Fingerprint masked_fingerprint(CsrView<pattern_t> mask,
                                             std::span<const std::uint64_t> words);

// The fingerprint of a sorted result without a mask (15.3.3).
[[nodiscard]] Fingerprint csr_fingerprint(const CsrWords& sorted);

// The record "spgemm masked-products" of the reference data, whatever its
// seed, if the record "spgemm input-rule" fits (15.3.6). No value for no
// data, another input rule, an absent record or a record of another kind.
[[nodiscard]] std::optional<offset_t> stored_masked_products(const ReferenceData* data);

}  // namespace sagmal::spgemm
