// The check of one K1 run (docs/architecture.md, 13.5 and 13.18). It works
// on value words (13.19), so it needs no semiring type and no Kokkos.

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"

namespace sagmal::spmv {

// The shared names of the check (kernel_check.hpp; architecture 15.1.3,
// DC9.1-8). The K1 names of 13.5 stay valid.
using kernels::CaseLabel;
using kernels::Expected;
using kernels::input_rule_key;
using kernels::no_reference_data;
using kernels::reference_does_not_fit;

struct CheckInput {
  std::span<const std::uint64_t> words;  // y after the call; `words` per row
  std::span<const mask_t> mask;          // empty: no mask
  std::int64_t kernel_calls;             // from the KernelRecord of the run
};

// The properties T, K1.1 and K1.2 in this order; the first violated one gives
// the verdict (13.18). T and K1.1 also run when K1.2 has no data; K1.2 then
// gives skip with the reason. A full expected result has `words` words for
// each row; the words of a row with mask 0 are not read.
// std::invalid_argument: the word count is not a multiple of semiring.words,
// the mask or the full expected result does not fit the rows.
// The fingerprint of a K1 result (13.19): one entry for each row with mask
// != 0 (each row without a mask), with the column 0. The check and the tool
// that makes the reference data call it. std::invalid_argument as
// check_spmv.
[[nodiscard]] Fingerprint result_fingerprint(const TestSemiringInfo& semiring,
                                             std::span<const std::uint64_t> words,
                                             std::span<const mask_t> mask);

[[nodiscard]] Verdict check_spmv(const TestSemiringInfo& semiring, const CheckInput& input,
                                 const Expected& expected, const CaseLabel& label);

// The text of one value, from its words (kernels::value_text with the kind
// of the semiring; 13.18).
[[nodiscard]] inline std::string value_text(const TestSemiringInfo& semiring,
                                            std::span<const std::uint64_t> words) {
  return kernels::value_text(semiring.kind, words);
}

// The value of the record "spmv input-rule" (13.16).
inline constexpr std::int64_t input_rule = 1;

// The Expected of one case on a graph (13.18): kernels::resolve_graph_expected
// with the part "spmv", its input rule and the checked rows.
[[nodiscard]] inline Expected resolve_graph_expected(const ReferenceData* data,
                                                     std::string_view key, std::uint64_t run_seed,
                                                     offset_t checked_rows) {
  return kernels::resolve_graph_expected(data, "spmv", input_rule, key, run_seed, checked_rows);
}

}  // namespace sagmal::spmv
