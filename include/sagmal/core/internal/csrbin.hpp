// The binary graph format .csrbin, version 1 (docs/decisions.md, ADR-005,
// point 2).

#pragma once

#include <array>
#include <cstdint>
#include <istream>
#include <ostream>
#include <string_view>

#include "sagmal/core/internal/normal_form.hpp"

namespace sagmal {

inline constexpr std::array<unsigned char, 8> csrbin_magic{0x89, 0x43, 0x53, 0x52,
                                                           0x0D, 0x0A, 0x1A, 0x0A};
inline constexpr std::uint32_t csrbin_version = 1;
inline constexpr std::uint32_t csrbin_byte_order_mark = 0x01020304;
inline constexpr std::int64_t csrbin_header_bytes = 64;

struct CsrbinContent {
  NormalForm form;         // the base form as stored
  bool symmetric = false;  // checked against the content
  std::uint64_t hash = 0;  // checked against the content
};

// The stream must be seekable. Throws InputError(source, byte, ...) and
// IoError.
[[nodiscard]] CsrbinContent read_csrbin(std::istream& in, std::string_view source,
                                        ValueCheck check);

// Throws std::invalid_argument if `form` is not a square normal form with
// finite values. Throws IoError(target, "cannot write the file") on a stream
// failure.
void write_csrbin(std::ostream& out, const NormalForm& form, std::string_view target);

}  // namespace sagmal
