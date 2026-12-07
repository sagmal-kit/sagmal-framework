// The device matrix and the copies between the host and the memory of a
// backend (docs/architecture.md, 13.1; ADR-002). Each function waits for its
// copy (exec.fence()), so the caller can time it as transfer_in_s or
// transfer_out_s (13.4).

#pragma once

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/device/device.hpp"

namespace sagmal {

namespace detail {

template <class T>
using HostUnmanaged = Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template <class T, class Space>
Kokkos::View<T*, Space> copy_to_device(const Space& exec, std::span<const T> host,
                                       const char* label) {
  // The label is a std::string: view_alloc reads a char pointer as memory.
  Kokkos::View<T*, Space> device(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, std::string(label)), host.size());
  const HostUnmanaged<const T> source(host.data(), host.size());
  Kokkos::deep_copy(exec, device, source);
  return device;
}

}  // namespace detail

// Owns the device arrays of one host matrix.
template <class V, class Space>
class DeviceMatrix {
 public:
  // Allocates and copies (deep_copy); returns after the copy.
  DeviceMatrix(const Space& exec, CsrView<V> host)
      : rows_(host.rows),
        cols_(host.cols),
        row_ptr_(detail::copy_to_device(exec, host.row_ptr, "sagmal::row_ptr")),
        col_idx_(detail::copy_to_device(exec, host.col_idx, "sagmal::col_idx")) {
    if constexpr (!std::is_same_v<V, pattern_t>) {
      values_ = detail::copy_to_device(exec, host.values, "sagmal::values");
    }
    exec.fence("sagmal::DeviceMatrix");
  }

  [[nodiscard]] DeviceCsr<V, Space> view() const noexcept {
    if constexpr (std::is_same_v<V, pattern_t>) {
      return DeviceCsr<V, Space>{rows_, cols_, row_ptr_, col_idx_};
    } else {
      return DeviceCsr<V, Space>{rows_, cols_, row_ptr_, col_idx_, values_};
    }
  }

 private:
  struct NoValues {};
  using Values =
      std::conditional_t<std::is_same_v<V, pattern_t>, NoValues, Kokkos::View<V*, Space>>;

  index_t rows_;
  index_t cols_;
  Kokkos::View<offset_t*, Space> row_ptr_;
  Kokkos::View<index_t*, Space> col_idx_;
  Values values_{};
};

// A new device vector with a copy of the host values; returns after the copy.
template <class T, class Space>
Kokkos::View<T*, Space> to_device(const Space& exec, std::span<const T> host) {
  auto device = detail::copy_to_device(exec, host, "sagmal::vector");
  exec.fence("sagmal::to_device");
  return device;
}

// Copies the device vector into the host span; returns after the copy.
// std::invalid_argument if the two sizes differ.
template <class T, class Space>
void to_host(const Space& exec, Kokkos::View<const T*, Space> device, std::span<T> host) {
  if (device.extent(0) != host.size()) {
    throw std::invalid_argument("to_host: the device vector has " +
                                std::to_string(device.extent(0)) + " values, the host span " +
                                std::to_string(host.size()));
  }
  const detail::HostUnmanaged<T> target(host.data(), host.size());
  Kokkos::deep_copy(exec, target, device);
  exec.fence("sagmal::to_host");
}

// The same for a View with values that can change, as a driver holds it.
template <class T, class Space>
void to_host(const Space& exec, Kokkos::View<T*, Space> device, std::span<T> host) {
  to_host(exec, Kokkos::View<const T*, Space>(device), host);
}

}  // namespace sagmal
