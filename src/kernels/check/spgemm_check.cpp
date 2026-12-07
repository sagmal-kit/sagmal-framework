// The check of one K2 run (docs/architecture.md, 15.3.3, 15.3.6 and 15.4).
// It hashes and compares value words that it gets; it forms no product
// (ADR-008, point 1).

#include "sagmal/kernels/internal/spgemm_check.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/kernels/internal/spgemm_inputs.hpp"

namespace sagmal::spgemm {

namespace {

using kernels::block_rows_text;
using kernels::CaseLabel;
using kernels::Expected;
using kernels::first_different_block;
using kernels::timer_message;

Verdict fail(std::string message) { return kernels::wrong_result(std::move(message)); }

std::string int_text(std::int64_t value) { return text::format_int(value); }

std::string word_text(const TestSemiringInfo& semiring, std::uint64_t word) {
  return kernels::value_text(semiring.kind, std::span<const std::uint64_t>(&word, 1));
}

// The comparison of a full result uses == on the values, so -0.0 equals 0.0
// (15.4.3; 11.5).
bool same_value(const TestSemiringInfo& semiring, std::uint64_t expected,
                std::uint64_t calculated) noexcept {
  if (expected == calculated) {
    return true;
  }
  return semiring.kind == kernels::ValueKind::real &&
         double_of_bits(expected) == double_of_bits(calculated);
}

// The begin of a K2.3 message about one entry of a small case.
std::string entry_text(const CaseLabel& label, index_t row, index_t col) {
  return "K2.3: case " + std::string(label.key) + ", row " + int_text(row) + ", column " +
         int_text(col) + ": ";
}

std::string block_text(const CaseLabel& label, index_t rows, std::size_t block,
                       const Fingerprint& expected, const Fingerprint& calculated) {
  return "K2.3: case " + std::string(label.key) + ", block " + std::to_string(block) + " (" +
         block_rows_text(rows, block) + "): expected block hash " +
         text::format_hex16(expected.blocks.at(block)) + ", calculated " +
         text::format_hex16(calculated.blocks.at(block)) + "; seed " +
         text::format_uint(label.seed);
}

// The structure of a mask view (require_csr_rows) and one word for each of
// its entries.
void require_mask(CsrView<pattern_t> mask, std::size_t words, std::string_view function) {
  require_csr_rows(mask, "mask", function);
  if (words != mask.col_idx.size()) {
    throw std::invalid_argument(std::string(function) + ": " + std::to_string(words) +
                                " words for " + std::to_string(mask.col_idx.size()) +
                                " mask entries");
  }
}

// K2.1 (15.4.2): the first violated point, or no value.
std::optional<std::string> structure_defect(const CsrWords& r, index_t rows, index_t cols) {
  if (r.rows != rows || r.cols != cols) {
    return "K2.1: the result has " + int_text(r.rows) + " rows and " + int_text(r.cols) +
           " columns; expected " + int_text(rows) + " rows and " + int_text(cols) + " columns";
  }
  const std::size_t ends = static_cast<std::size_t>(rows) + 1;
  if (r.row_ptr.size() != ends) {
    return "K2.1: row_ptr has " + std::to_string(r.row_ptr.size()) + " entries; expected " +
           std::to_string(ends) + " (rows + 1)";
  }
  if (r.row_ptr[0] != 0) {
    return "K2.1: row_ptr[0] is " + int_text(r.row_ptr[0]) + "; expected 0";
  }
  for (std::size_t i = 0; i + 1 < ends; ++i) {
    if (r.row_ptr[i + 1] < r.row_ptr[i]) {
      return "K2.1: row_ptr decreases at row " + std::to_string(i) + ", from " +
             int_text(r.row_ptr[i]) + " to " + int_text(r.row_ptr[i + 1]);
    }
  }
  const offset_t end = r.row_ptr.back();
  if (end != static_cast<offset_t>(r.col_idx.size()) ||
      end != static_cast<offset_t>(r.words.size())) {
    return "K2.1: row_ptr ends with " + int_text(end) + "; col_idx has " +
           std::to_string(r.col_idx.size()) + " entries and values has " +
           std::to_string(r.words.size());
  }
  return std::nullopt;
}

// K2.2 on sorted rows (15.4.2): a, then b.
std::optional<std::string> column_defect(const CsrWords& r) {
  const auto rows = static_cast<std::size_t>(r.rows);
  for (std::size_t i = 0; i < rows; ++i) {
    for (auto k = static_cast<std::size_t>(r.row_ptr[i]);
         k < static_cast<std::size_t>(r.row_ptr[i + 1]); ++k) {
      const index_t col = r.col_idx[k];
      if (col < 0 || col >= r.cols) {
        return "K2.2: row " + std::to_string(i) + " has the column " + int_text(col) +
               "; the result has " + int_text(r.cols) + " columns";
      }
    }
  }
  for (std::size_t i = 0; i < rows; ++i) {
    for (auto k = static_cast<std::size_t>(r.row_ptr[i]) + 1;
         k < static_cast<std::size_t>(r.row_ptr[i + 1]); ++k) {
      if (r.col_idx[k] == r.col_idx[k - 1]) {
        return "K2.2: row " + std::to_string(i) + " has the column " + int_text(r.col_idx[k]) +
               " two times";
      }
    }
  }
  return std::nullopt;
}

// K2.3 of a small case with a mask: one walk over the entries of the mask.
Verdict check_masked_full(const TestSemiringInfo& semiring, const MaskedRun& run,
                          const std::vector<std::uint64_t>& expected, const CaseLabel& label) {
  if (expected.size() != run.words.size()) {
    throw std::invalid_argument("check_masked: the expected result has " +
                                std::to_string(expected.size()) + " values for " +
                                std::to_string(run.words.size()) + " mask entries");
  }
  for (index_t i = 0; i < run.mask.rows; ++i) {
    const auto begin = static_cast<std::size_t>(run.mask.row_ptr[static_cast<std::size_t>(i)]);
    const auto end = static_cast<std::size_t>(run.mask.row_ptr[static_cast<std::size_t>(i) + 1]);
    for (std::size_t k = begin; k < end; ++k) {
      if (!same_value(semiring, expected[k], run.words[k])) {
        return fail(entry_text(label, i, run.mask.col_idx[k]) + "expected " +
                    word_text(semiring, expected[k]) + ", calculated " +
                    word_text(semiring, run.words[k]));
      }
    }
  }
  return Verdict{};
}

// K2.3 of a small case without a mask: one walk in row order, then column
// order, over the expected and the calculated entries (15.4.3).
Verdict check_unmasked_full(const TestSemiringInfo& semiring, const CsrWords& got,
                            const Expected& expected, const CaseLabel& label) {
  const std::vector<offset_t>& e_ptr = expected.full_row_ptr;
  const std::vector<index_t>& e_col = expected.full_col_idx;
  const std::vector<std::uint64_t>& e_word = expected.full;
  if (e_ptr.size() != got.row_ptr.size() || e_col.size() != e_word.size() || e_ptr.front() != 0 ||
      e_ptr.back() != static_cast<offset_t>(e_col.size()) ||
      !std::is_sorted(e_ptr.begin(), e_ptr.end())) {
    throw std::invalid_argument("check_unmasked: the expected result does not fit the rows");
  }
  for (std::size_t i = 0; i + 1 < e_ptr.size(); ++i) {
    const auto row = static_cast<index_t>(i);
    auto p = static_cast<std::size_t>(e_ptr[i]);
    const auto p_end = static_cast<std::size_t>(e_ptr[i + 1]);
    auto q = static_cast<std::size_t>(got.row_ptr[i]);
    const auto q_end = static_cast<std::size_t>(got.row_ptr[i + 1]);
    while (p < p_end || q < q_end) {
      if (q == q_end || (p < p_end && e_col[p] < got.col_idx[q])) {
        return fail(entry_text(label, row, e_col[p]) + "expected " +
                    word_text(semiring, e_word[p]) + ", calculated no entry");
      }
      if (p == p_end || got.col_idx[q] < e_col[p]) {
        return fail(entry_text(label, row, got.col_idx[q]) + "expected no entry, calculated " +
                    word_text(semiring, got.words[q]));
      }
      if (!same_value(semiring, e_word[p], got.words[q])) {
        return fail(entry_text(label, row, e_col[p]) + "expected " +
                    word_text(semiring, e_word[p]) + ", calculated " +
                    word_text(semiring, got.words[q]));
      }
      ++p;
      ++q;
    }
  }
  return Verdict{};
}

// K2.3 of a case on a graph without a mask: another number of entries is a
// failure, not a skip (15.3.4, 15.4.3).
Verdict check_unmasked_fingerprint(const CsrWords& got, const Fingerprint& expected,
                                   const CaseLabel& label) {
  const Fingerprint calculated = csr_fingerprint(got);
  const std::optional<std::size_t> block = first_different_block(expected, calculated);
  if (calculated.entries != expected.entries) {
    std::string message = "K2.3: case " + std::string(label.key) + ": the result has " +
                          int_text(calculated.entries) + " entries; expected " +
                          int_text(expected.entries);
    if (block.has_value()) {
      message += "; first wrong block " + std::to_string(*block) + " (" +
                 block_rows_text(got.rows, *block) + ")";
    }
    return fail(message + "; seed " + text::format_uint(label.seed));
  }
  if (block.has_value()) {
    return fail(block_text(label, got.rows, *block, expected, calculated));
  }
  return Verdict{};
}

}  // namespace

Verdict check_masked(const TestSemiringInfo& semiring, const MaskedRun& run,
                     const Expected& expected, const CaseLabel& label) {
  require_mask(run.mask, run.words.size(), "check_masked");

  // T (10.6).
  if (run.kernel_calls != 1) {
    return fail(timer_message(run.kernel_calls));
  }

  // K2.3. The result has the pattern of the mask by its form (15.4.2).
  switch (expected.kind) {
    case Expected::Kind::skip:
      return Verdict{Status::skip, Failure::none, expected.skip_reason};
    case Expected::Kind::full:
      return check_masked_full(semiring, run, expected.full, label);
    case Expected::Kind::fingerprint: {
      const Fingerprint calculated = masked_fingerprint(run.mask, run.words);
      if (calculated.entries != expected.fingerprint.entries) {
        // The record does not fit the mask of this framework version (13.18).
        return Verdict{Status::skip, Failure::none, std::string(kernels::reference_does_not_fit)};
      }
      if (const auto block = first_different_block(expected.fingerprint, calculated)) {
        return fail(block_text(label, run.mask.rows, *block, expected.fingerprint, calculated));
      }
      return Verdict{};
    }
  }
  throw std::logic_error("check_masked: unknown kind of the expected result");
}

Verdict check_unmasked(const TestSemiringInfo& semiring, UnmaskedRun& run, const Expected& expected,
                       const CaseLabel& label) {
  if (run.result == nullptr || run.rows < 0 || run.cols < 0) {
    throw std::invalid_argument("check_unmasked: no result, or a size below 0");
  }
  CsrWords& result = *run.result;

  // K2.1 runs before T, so that the structure is known whatever T gives
  // (15.4.1): the result file of a run without the timer line needs it.
  const std::optional<std::string> k21 = structure_defect(result, run.rows, run.cols);
  if (k21.has_value()) {
    run.structure = Structure::broken;
  } else {
    sort_rows(result);
    run.structure = Structure::sorted;
  }

  // The verdict names the first violated property in the order T, K2.1,
  // K2.2, K2.3 (15.4.2).
  if (run.kernel_calls != 1) {
    return fail(timer_message(run.kernel_calls));
  }
  if (k21.has_value()) {
    return fail(*k21);
  }
  if (auto k22 = column_defect(result)) {
    return fail(std::move(*k22));
  }
  switch (expected.kind) {
    case Expected::Kind::skip:
      return Verdict{Status::skip, Failure::none, expected.skip_reason};
    case Expected::Kind::full:
      return check_unmasked_full(semiring, result, expected, label);
    case Expected::Kind::fingerprint:
      return check_unmasked_fingerprint(result, expected.fingerprint, label);
  }
  throw std::logic_error("check_unmasked: unknown kind of the expected result");
}

void sort_rows(CsrWords& result) {
  if (result.rows < 0 || structure_defect(result, result.rows, result.cols).has_value()) {
    throw std::invalid_argument("sort_rows: the result fails K2.1");
  }
  // One buffer of (column, word) pairs for the longest unsorted row (15.4.4).
  std::vector<std::pair<index_t, std::uint64_t>> buffer;
  const auto rows = static_cast<std::size_t>(result.rows);
  for (std::size_t i = 0; i < rows; ++i) {
    const auto begin = static_cast<std::size_t>(result.row_ptr[i]);
    const auto end = static_cast<std::size_t>(result.row_ptr[i + 1]);
    const auto first = result.col_idx.begin() + static_cast<std::ptrdiff_t>(begin);
    const auto last = result.col_idx.begin() + static_cast<std::ptrdiff_t>(end);
    if (std::is_sorted(first, last)) {
      continue;
    }
    buffer.clear();
    for (std::size_t k = begin; k < end; ++k) {
      buffer.emplace_back(result.col_idx[k], result.words[k]);
    }
    std::sort(buffer.begin(), buffer.end());
    for (std::size_t k = begin; k < end; ++k) {
      result.col_idx[k] = buffer[k - begin].first;
      result.words[k] = buffer[k - begin].second;
    }
  }
}

namespace {

// The fingerprint of the entries of a checked CSR structure, one word for
// each entry, row by row.
Fingerprint rows_fingerprint(index_t rows, std::span<const offset_t> row_ptr,
                             std::span<const index_t> col_idx,
                             std::span<const std::uint64_t> words) {
  FingerprintBuilder builder(rows);
  for (index_t i = 0; i < rows; ++i) {
    const auto begin = static_cast<std::size_t>(row_ptr[static_cast<std::size_t>(i)]);
    const auto end = static_cast<std::size_t>(row_ptr[static_cast<std::size_t>(i) + 1]);
    for (std::size_t k = begin; k < end; ++k) {
      builder.add(i, col_idx[k], words.subspan(k, 1));
    }
  }
  return builder.finish();
}

}  // namespace

Fingerprint masked_fingerprint(CsrView<pattern_t> mask, std::span<const std::uint64_t> words) {
  require_mask(mask, words.size(), "masked_fingerprint");
  return rows_fingerprint(mask.rows, mask.row_ptr, mask.col_idx, words);
}

Fingerprint csr_fingerprint(const CsrWords& sorted) {
  if (sorted.rows < 0 || structure_defect(sorted, sorted.rows, sorted.cols).has_value()) {
    throw std::invalid_argument("csr_fingerprint: the result fails K2.1");
  }
  return rows_fingerprint(sorted.rows, sorted.row_ptr, sorted.col_idx, sorted.words);
}

std::optional<offset_t> stored_masked_products(const ReferenceData* data) {
  if (data == nullptr) {
    return std::nullopt;
  }
  try {
    if (!data->contains(part_name, kernels::input_rule_key) ||
        data->integer(part_name, kernels::input_rule_key) != input_rule ||
        !data->contains(part_name, masked_products_key)) {
      return std::nullopt;
    }
    const std::int64_t products = data->integer(part_name, masked_products_key);
    if (products < 0) {
      return std::nullopt;
    }
    return products;
  } catch (const InputError&) {
    // A record of another kind (reference_data.hpp).
    return std::nullopt;
  }
}

}  // namespace sagmal::spgemm
