// The semiring concept and the semirings that the framework supplies
// (docs/architecture.md, 10.3 and 13.14; ADR-010, point 1). Student code
// uses them. A semiring is not a kernel, so this is public (ADR-008).

#pragma once

#include <Kokkos_Core.hpp>
#include <concepts>
#include <cstdint>
#include <type_traits>

#include "sagmal/core/types.hpp"

namespace sagmal {

template <class S>
concept Semiring =
    requires(const typename S::a_type& a,                     // matrix value
             const typename S::x_type& x,                     // vector value
             const typename S::value_type& v) {               // result value
      { S::zero() } -> std::same_as<typename S::value_type>;  // neutral element of add
      { S::add(v, v) } -> std::same_as<typename S::value_type>;
      { S::mul(a, x) } -> std::same_as<typename S::value_type>;
    } &&
    std::is_trivially_copyable_v<typename S::a_type> &&
    std::is_trivially_copyable_v<typename S::x_type> &&
    std::is_trivially_copyable_v<typename S::value_type>;

// A pair with a lexicographic order (13.14). A tie of `first` goes to the
// larger `second`.
template <class A, class B>
struct Pair {
  A first;
  B second;

  friend KOKKOS_FUNCTION constexpr bool operator==(const Pair& p, const Pair& q) {
    return p.first == q.first && p.second == q.second;
  }
  friend KOKKOS_FUNCTION constexpr bool operator<(const Pair& p, const Pair& q) {
    return p.first < q.first || (p.first == q.first && p.second < q.second);
  }
};

// (+, *) on T.
template <class T>
struct PlusTimes {
  using a_type = T;
  using x_type = T;
  using value_type = T;
  KOKKOS_FUNCTION static T zero() { return T{}; }
  KOKKOS_FUNCTION static T add(const T& p, const T& q) { return p + q; }
  KOKKOS_FUNCTION static T mul(const T& a, const T& x) { return a * x; }
};

// (+, second) on T: the matrix values are not read.
template <class T>
struct PlusSecond {
  using a_type = pattern_t;
  using x_type = T;
  using value_type = T;
  KOKKOS_FUNCTION static T zero() { return T{}; }
  KOKKOS_FUNCTION static T add(const T& p, const T& q) { return p + q; }
  KOKKOS_FUNCTION static T mul(const pattern_t& /*a*/, const T& x) { return x; }
};

// (+, pair) on T: each product is 1, so the result counts the products
// (architecture 15.2.3). The matrix values are not read.
template <class T>
struct PlusPair {
  using a_type = pattern_t;
  using x_type = pattern_t;
  using value_type = T;
  KOKKOS_FUNCTION static T zero() { return T{}; }
  KOKKOS_FUNCTION static T add(const T& p, const T& q) { return p + q; }
  KOKKOS_FUNCTION static T mul(const pattern_t& /*a*/, const pattern_t& /*b*/) { return T{1}; }
};

// (min, second) on T, with the largest value as zero (10.3).
template <class T, T Largest>
struct MinSecond {
  using a_type = pattern_t;
  using x_type = T;
  using value_type = T;
  KOKKOS_FUNCTION static T zero() { return Largest; }
  KOKKOS_FUNCTION static T add(const T& p, const T& q) { return p < q ? p : q; }
  KOKKOS_FUNCTION static T mul(const pattern_t& /*a*/, const T& x) { return x; }
};

namespace detail {

// The lowest value of a type, as a literal: device code uses no
// std::numeric_limits (13.14).
template <class T>
struct Lowest;

template <>
struct Lowest<std::int64_t> {
  KOKKOS_FUNCTION static constexpr std::int64_t value() { return -9223372036854775807LL - 1; }
};

template <>
struct Lowest<std::int32_t> {
  KOKKOS_FUNCTION static constexpr std::int32_t value() { return -2147483647 - 1; }
};

template <>
struct Lowest<double> {
  KOKKOS_FUNCTION static constexpr double value() { return -1.7976931348623157e308; }
};

template <class A, class B>
struct Lowest<Pair<A, B>> {
  KOKKOS_FUNCTION static constexpr Pair<A, B> value() {
    return {Lowest<A>::value(), Lowest<B>::value()};
  }
};

}  // namespace detail

// (max, second) on T, with the lowest value of T as zero.
template <class T>
struct MaxSecond {
  using a_type = pattern_t;
  using x_type = T;
  using value_type = T;
  KOKKOS_FUNCTION static T zero() { return detail::Lowest<T>::value(); }
  KOKKOS_FUNCTION static T add(const T& p, const T& q) { return p < q ? q : p; }
  KOKKOS_FUNCTION static T mul(const pattern_t& /*a*/, const T& x) { return x; }
};

// (max, (a, x)): the largest weight with its index (13.14). zero() is
// {-DBL_MAX, INT32_MIN}, a finite value.
struct MaxWeightIndex {
  using a_type = double;
  using x_type = index_t;
  using value_type = Pair<double, index_t>;
  KOKKOS_FUNCTION static value_type zero() { return detail::Lowest<value_type>::value(); }
  KOKKOS_FUNCTION static value_type add(const value_type& p, const value_type& q) {
    return p < q ? q : p;
  }
  KOKKOS_FUNCTION static value_type mul(const double& a, const index_t& x) { return {a, x}; }
};

}  // namespace sagmal
