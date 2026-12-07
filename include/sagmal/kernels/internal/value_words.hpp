// The value words of the value types of the test semirings
// (docs/architecture.md, 13.19). The typed drivers of K1 and K2 convert the
// results to words after the copy to the host, and K1 converts x from words
// before the copy to the device. The names are in sagmal::kernels; the K1
// names in sagmal::spmv stay as aliases (architecture 15.1.3, DC9.1-8).

#pragma once

#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/semiring.hpp"

namespace sagmal::kernels {

// ValueTraits<V>::words is 1 or 2; write(v, out) writes the words of v to
// out[0 .. words-1]; read(in) makes the value from its words.
template <class V>
struct ValueTraits;

// word(double d) = canonical(d): +0.0 and -0.0 give 0 (12.6; the zero rule of
// 11.5).
template <>
struct ValueTraits<double> {
  static constexpr int words = 1;
  static void write(double v, std::uint64_t* out) noexcept { out[0] = canonical_bits(v); }
  [[nodiscard]] static double read(const std::uint64_t* in) noexcept { return double_of_bits(*in); }
};

// word(v) = (uint64)(int64) v: two's complement, extended with its sign.
template <>
struct ValueTraits<std::int64_t> {
  static constexpr int words = 1;
  static void write(std::int64_t v, std::uint64_t* out) noexcept {
    out[0] = static_cast<std::uint64_t>(v);
  }
  [[nodiscard]] static std::int64_t read(const std::uint64_t* in) noexcept {
    return static_cast<std::int64_t>(in[0]);
  }
};

template <>
struct ValueTraits<std::int32_t> {
  static constexpr int words = 1;
  static void write(std::int32_t v, std::uint64_t* out) noexcept {
    out[0] = static_cast<std::uint64_t>(static_cast<std::int64_t>(v));
  }
  // The caller gives a word in the range of int32 (the reader checks it).
  [[nodiscard]] static std::int32_t read(const std::uint64_t* in) noexcept {
    return static_cast<std::int32_t>(static_cast<std::int64_t>(in[0]));
  }
};

// words(Pair{a, b}) = word(a), word(b).
template <class A, class B>
struct ValueTraits<Pair<A, B>> {
  static constexpr int words = ValueTraits<A>::words + ValueTraits<B>::words;
  static_assert(words == 2, "a pair of the test semirings has two one-word members");
  static void write(const Pair<A, B>& v, std::uint64_t* out) noexcept {
    ValueTraits<A>::write(v.first, out);
    ValueTraits<B>::write(v.second, out + 1);
  }
  [[nodiscard]] static Pair<A, B> read(const std::uint64_t* in) noexcept {
    return {ValueTraits<A>::read(in), ValueTraits<B>::read(in + 1)};
  }
};

// The words of all values, `ValueTraits<V>::words` for each value.
template <class V>
[[nodiscard]] std::vector<std::uint64_t> to_words(std::span<const V> values) {
  constexpr auto n = static_cast<std::size_t>(ValueTraits<V>::words);
  std::vector<std::uint64_t> words(values.size() * n);
  for (std::size_t i = 0; i < values.size(); ++i) {
    ValueTraits<V>::write(values[i], words.data() + (i * n));
  }
  return words;
}

// The values of the words. The word count is a multiple of the words of V.
template <class V>
[[nodiscard]] std::vector<V> from_words(std::span<const std::uint64_t> words) {
  constexpr auto n = static_cast<std::size_t>(ValueTraits<V>::words);
  std::vector<V> values(words.size() / n);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = ValueTraits<V>::read(words.data() + (i * n));
  }
  return values;
}

// The matrix of a case with the type A of the semiring: the view without
// values (pattern_view) for a semiring that does not read the values (10.2).
template <class A>
[[nodiscard]] CsrView<A> view_as(const CsrView<weight_t>& matrix) {
  if constexpr (std::is_same_v<A, pattern_t>) {
    return pattern_view(matrix);
  } else {
    static_assert(std::is_same_v<A, weight_t>, "a test semiring reads double matrix values");
    return matrix;
  }
}

}  // namespace sagmal::kernels

namespace sagmal::spmv {

using kernels::from_words;
using kernels::to_words;
using kernels::ValueTraits;

namespace detail {
using kernels::view_as;
}  // namespace detail

}  // namespace sagmal::spmv
