// The parts of the check that K1 and K2 share (docs/architecture.md, 13.5,
// 13.18 and 15.4.1).

#include "sagmal/kernels/internal/kernel_check.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal::kernels {

namespace {

std::string int_text(std::uint64_t word) {
  return text::format_int(static_cast<std::int64_t>(word));
}

}  // namespace

VectorKind vector_kind_of(ValueKind kind) noexcept {
  switch (kind) {
    case ValueKind::real:
      return VectorKind::real;
    case ValueKind::integer:
      return VectorKind::integer;
    case ValueKind::int_int:
      return VectorKind::int_int;
    case ValueKind::real_int:
      return VectorKind::real_int;
  }
  return VectorKind::real;
}

Verdict wrong_result(std::string message) {
  return Verdict{Status::fail, Failure::wrong_result, std::move(message)};
}

std::string timer_message(std::int64_t calls) {
  const std::string count =
      text::format_int(calls) + (calls == 1 ? " kernel call" : " kernel calls");
  if (calls == 0) {
    return "timer line: " + count +
           "; the first line of each kernel function must be the timer line";
  }
  return "timer line: " + count +
         "; each kernel function must have exactly one timer line, as its first line";
}

std::string value_text(ValueKind kind, std::span<const std::uint64_t> words) {
  switch (kind) {
    case ValueKind::real:
      return text::format_real_shortest(double_of_bits(words[0]));
    case ValueKind::integer:
      return int_text(words[0]);
    case ValueKind::int_int:
      return "(" + int_text(words[0]) + ", " + int_text(words[1]) + ")";
    case ValueKind::real_int:
      return "(" + text::format_real_shortest(double_of_bits(words[0])) + ", " +
             int_text(words[1]) + ")";
  }
  return {};
}

std::string block_rows_text(index_t rows, std::size_t block) {
  const index_t first = fingerprint_block_begin(rows, block);
  const index_t last = fingerprint_block_begin(rows, block + 1) - 1;
  if (first > last) {
    return "no rows";
  }
  return "rows " + std::to_string(first) + " to " + std::to_string(last);
}

std::optional<std::size_t> first_different_block(const Fingerprint& expected,
                                                 const Fingerprint& calculated) {
  for (std::size_t b = 0; b < fingerprint_blocks; ++b) {
    if (expected.blocks.at(b) != calculated.blocks.at(b)) {
      return b;
    }
  }
  return std::nullopt;
}

Expected resolve_graph_expected(const ReferenceData* data, std::string_view part,
                                std::int64_t input_rule, std::string_view key,
                                std::uint64_t run_seed, std::optional<offset_t> checked) {
  if (data == nullptr) {
    return Expected{std::string(no_reference_data)};
  }
  if (data->seed() != run_seed) {
    return Expected{"the reference data is for seed " + text::format_uint(data->seed()) +
                    "; this run uses seed " + text::format_uint(run_seed) + "; use --reference"};
  }
  try {
    if (!data->contains(part, input_rule_key) ||
        data->integer(part, input_rule_key) != input_rule) {
      return Expected{std::string(reference_does_not_fit)};
    }
    if (!data->contains(part, key)) {
      return Expected{"the reference data has no record '" + std::string(part) + " " +
                      std::string(key) + "'"};
    }
    const Fingerprint& record = data->fingerprint(part, key);
    if (checked.has_value() && record.entries != *checked) {
      return Expected{std::string(reference_does_not_fit)};
    }
    return Expected{record};
  } catch (const InputError&) {
    // A record of another kind (reference_data.hpp): no reader exception
    // reaches a run (13.18).
    return Expected{std::string(reference_does_not_fit)};
  }
}

}  // namespace sagmal::kernels
