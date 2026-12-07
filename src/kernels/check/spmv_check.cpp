// The check of one K1 run (docs/architecture.md, 11.5, 13.18 and 13.19).

#include "sagmal/kernels/internal/spmv_check.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal::spmv {

namespace {

using kernels::block_rows_text;
using kernels::first_different_block;
using kernels::timer_message;

Verdict fail(std::string message) { return kernels::wrong_result(std::move(message)); }

bool same_words(std::span<const std::uint64_t> a, std::span<const std::uint64_t> b) noexcept {
  for (std::size_t k = 0; k < a.size(); ++k) {
    if (a[k] != b[k]) {
      return false;
    }
  }
  return true;
}

bool checked(std::span<const mask_t> mask, std::size_t row) noexcept {
  return mask.empty() || mask[row] != 0;
}

Verdict check_full(const TestSemiringInfo& semiring, const CheckInput& input,
                   const std::vector<std::uint64_t>& expected, std::size_t rows,
                   const CaseLabel& label) {
  const auto w = static_cast<std::size_t>(semiring.words);
  if (expected.size() != rows * w) {
    throw std::invalid_argument("check_spmv: the expected result has " +
                                std::to_string(expected.size()) + " words for " +
                                std::to_string(rows) + " rows");
  }
  for (std::size_t i = 0; i < rows; ++i) {
    if (!checked(input.mask, i)) {
      continue;
    }
    const auto want = std::span<const std::uint64_t>(expected).subspan(i * w, w);
    const auto got = input.words.subspan(i * w, w);
    if (!same_words(want, got)) {
      return fail("K1.2: case " + std::string(label.key) + ", row " + std::to_string(i) +
                  ": expected " + value_text(semiring, want) + ", calculated " +
                  value_text(semiring, got));
    }
  }
  return Verdict{};
}

Verdict check_fingerprint(const TestSemiringInfo& semiring, const CheckInput& input,
                          const Fingerprint& expected, std::size_t rows, const CaseLabel& label) {
  const auto n = static_cast<index_t>(rows);
  const Fingerprint got = result_fingerprint(semiring, input.words, input.mask);
  if (got.entries != expected.entries) {
    // The record does not fit the mask of this framework version (13.18).
    return Verdict{Status::skip, Failure::none, std::string(reference_does_not_fit)};
  }
  if (const auto b = first_different_block(expected, got)) {
    return fail("K1.2: case " + std::string(label.key) + ", block " + std::to_string(*b) + " (" +
                block_rows_text(n, *b) + "): expected block hash " +
                text::format_hex16(expected.blocks.at(*b)) + ", calculated " +
                text::format_hex16(got.blocks.at(*b)) + "; seed " + text::format_uint(label.seed));
  }
  return Verdict{};
}

}  // namespace

Fingerprint result_fingerprint(const TestSemiringInfo& semiring,
                               std::span<const std::uint64_t> words, std::span<const mask_t> mask) {
  const auto w = static_cast<std::size_t>(semiring.words);
  if (w == 0 || words.size() % w != 0) {
    throw std::invalid_argument("result_fingerprint: " + std::to_string(words.size()) +
                                " words are not a multiple of " + std::to_string(w));
  }
  const std::size_t rows = words.size() / w;
  if (!mask.empty() && mask.size() != rows) {
    throw std::invalid_argument("result_fingerprint: the mask has " + std::to_string(mask.size()) +
                                " entries for " + std::to_string(rows) + " rows");
  }
  std::vector<FingerprintEntry> entries;
  entries.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    if (checked(mask, i)) {
      entries.push_back(FingerprintEntry{static_cast<index_t>(i), 0, words.subspan(i * w, w)});
    }
  }
  return fingerprint(static_cast<index_t>(rows), entries);
}

Verdict check_spmv(const TestSemiringInfo& semiring, const CheckInput& input,
                   const Expected& expected, const CaseLabel& label) {
  const auto w = static_cast<std::size_t>(semiring.words);
  if (w == 0 || input.words.size() % w != 0) {
    throw std::invalid_argument("check_spmv: " + std::to_string(input.words.size()) +
                                " words are not a multiple of " + std::to_string(w));
  }
  const std::size_t rows = input.words.size() / w;
  if (!input.mask.empty() && input.mask.size() != rows) {
    throw std::invalid_argument("check_spmv: the mask has " + std::to_string(input.mask.size()) +
                                " entries for " + std::to_string(rows) + " rows");
  }

  // T (10.6).
  if (input.kernel_calls != 1) {
    return fail(timer_message(input.kernel_calls));
  }

  // K1.1: each row with mask 0 still holds the sentinel (13.17).
  const auto prefill = std::span<const std::uint64_t>(semiring.prefill_words).first(w);
  for (std::size_t i = 0; i < rows; ++i) {
    if (checked(input.mask, i)) {
      continue;
    }
    const auto got = input.words.subspan(i * w, w);
    if (!same_words(prefill, got)) {
      return fail("K1.1: row " + std::to_string(i) + " has mask 0 and was changed from " +
                  value_text(semiring, prefill) + " to " + value_text(semiring, got));
    }
  }

  // K1.2.
  switch (expected.kind) {
    case Expected::Kind::skip:
      return Verdict{Status::skip, Failure::none, expected.skip_reason};
    case Expected::Kind::full:
      return check_full(semiring, input, expected.full, rows, label);
    case Expected::Kind::fingerprint:
      return check_fingerprint(semiring, input, expected.fingerprint, rows, label);
  }
  throw std::logic_error("check_spmv: unknown kind of the expected result");
}

}  // namespace sagmal::spmv
