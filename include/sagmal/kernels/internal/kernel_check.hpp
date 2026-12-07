// The parts of the check that the kernels K1 and K2 share
// (docs/architecture.md, 13.5, 13.18 and 15.4.1): the value kinds, the
// expected result, the label of a case, the texts of the timer property and
// of the skip reasons, and the resolution of the reference data of a case on
// a graph. It works on value words (13.19), so it needs no semiring type and
// no Kokkos (section 3, rule 2).

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::kernels {

// The kinds of the values of the test semirings (13.21).
enum class ValueKind : std::uint8_t { real, integer, int_int, real_int };

// The kind of a vector or matrix file that holds values of this kind (13.21).
[[nodiscard]] VectorKind vector_kind_of(ValueKind kind) noexcept;

// What the last property of a check compares with: a skip reason, a full
// result or a fingerprint. Only the member of the kind has a value; the
// others keep their defaults.
// A plain struct, not a std::variant: nvcc 12.2 (the minimum CUDA version,
// ADR-007, point 2) with libstdc++ 12 in C++20 mode cannot destroy a
// std::variant with a non-trivial alternative.
struct Expected {
  enum class Kind : std::uint8_t { skip, full, fingerprint };

  Kind kind = Kind::skip;
  std::string skip_reason;
  // K1: the words of each row. K2: one word for each entry, of the mask, or
  // of the result without a mask (15.4.1).
  std::vector<std::uint64_t> full;
  // K2, a small case without a mask: the rows of the expected result.
  // Empty for K1 and for a case with a mask.
  std::vector<offset_t> full_row_ptr;
  std::vector<index_t> full_col_idx;
  Fingerprint fingerprint;

  Expected() = default;  // a skip with an empty reason
  explicit Expected(std::string reason) : skip_reason(std::move(reason)) {}
  explicit Expected(std::vector<std::uint64_t> words) : kind(Kind::full), full(std::move(words)) {}
  // A full result without a mask (K2).
  Expected(std::vector<offset_t> row_ptr, std::vector<index_t> col_idx,
           std::vector<std::uint64_t> words)
      : kind(Kind::full),
        full(std::move(words)),
        full_row_ptr(std::move(row_ptr)),
        full_col_idx(std::move(col_idx)) {}
  explicit Expected(const Fingerprint& value) : kind(Kind::fingerprint), fingerprint(value) {}
};

struct CaseLabel {  // for messages
  std::string_view key;
  std::uint64_t seed;
  bool small_case;
};

// The verdict fail with wrong_result and the message (11.1).
[[nodiscard]] Verdict wrong_result(std::string message);

// The message of the property T: the timer line counted `calls` calls, not
// exactly 1 (10.6; 13.18 and DI 21).
[[nodiscard]] std::string timer_message(std::int64_t calls);

// The text of one value, from its words: a real as 12.4 (shortest), an
// integer, or a pair as "(4, -2)" (13.18).
[[nodiscard]] std::string value_text(ValueKind kind, std::span<const std::uint64_t> words);

// "rows 24848 to 37271", or "no rows" for an empty block (13.18, DI 21).
[[nodiscard]] std::string block_rows_text(index_t rows, std::size_t block);

// The first block in which the two fingerprints differ. No value if all 64
// blocks agree (the entry counts are not compared).
[[nodiscard]] std::optional<std::size_t> first_different_block(const Fingerprint& expected,
                                                               const Fingerprint& calculated);

// The skip reasons of the last property (13.18).
inline constexpr std::string_view no_reference_data = "no reference data for this graph";
inline constexpr std::string_view reference_does_not_fit =
    "the reference data does not fit the inputs of this framework version; use the current "
    "reference files";

// The key of the record "<part> input-rule" (13.16, 15.3.4).
inline constexpr std::string_view input_rule_key = "input-rule";

// The Expected of one case on a graph, resolved once before the runs (13.18,
// 13.9; architecture 15.4.1): a fingerprint, or the skip reason of the table
// of 13.18. `data` is null when no reference data file exists. The record
// "<part> input-rule" must have the value `input_rule`. With `checked`, a
// record with another entry count gives reference_does_not_fit; without it,
// the check compares the count (a K2 result without a mask). It never throws
// for a record of another kind: that gives reference_does_not_fit.
[[nodiscard]] Expected resolve_graph_expected(const ReferenceData* data, std::string_view part,
                                              std::int64_t input_rule, std::string_view key,
                                              std::uint64_t run_seed,
                                              std::optional<offset_t> checked);

}  // namespace sagmal::kernels
