// The device view of a CSR matrix and the device timers of student code
// (docs/architecture.md, 10.2, 10.6 and 13.2).

#pragma once

#include <Kokkos_Core.hpp>
#include <string_view>
#include <utility>

#include "sagmal/core/run_context.hpp"
#include "sagmal/core/timer.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// Device: what a Kokkos form sees. It does not own the arrays.
template <class V, class Space>
struct DeviceCsr {
  index_t rows = 0;
  index_t cols = 0;
  Kokkos::View<const offset_t*, Space> row_ptr;  // rows + 1 entries
  Kokkos::View<const index_t*, Space> col_idx;
  Kokkos::View<const V*, Space> values;

  KOKKOS_FUNCTION offset_t entries() const { return static_cast<offset_t>(col_idx.extent(0)); }
  // Precondition: 0 <= k < entries(). No check, because kernels call it in
  // the inner loop.
  KOKKOS_FUNCTION const V& value(offset_t k) const { return values(k); }
};

// The device view of a matrix without values. It has no View `values`.
template <class Space>
struct DeviceCsr<pattern_t, Space> {
  index_t rows = 0;
  index_t cols = 0;
  Kokkos::View<const offset_t*, Space> row_ptr;  // rows + 1 entries
  Kokkos::View<const index_t*, Space> col_idx;

  KOKKOS_FUNCTION offset_t entries() const { return static_cast<offset_t>(col_idx.extent(0)); }
  KOKKOS_FUNCTION pattern_t value(offset_t /*k*/) const { return {}; }
};

// The device view of a matrix without its values (architecture 15.2.2,
// 15.5.3). A host function: it copies the handles of row_ptr and col_idx, not
// the data.
template <class V, class Space>
[[nodiscard]] DeviceCsr<pattern_t, Space> pattern_view(const DeviceCsr<V, Space>& m) {
  return DeviceCsr<pattern_t, Space>{m.rows, m.cols, m.row_ptr, m.col_idx};
}

namespace detail {

// The base of the device timers: it calls exec.fence() before the member
// timer of the derived class starts (13.2).
template <class Space>
class FenceFirst {
 protected:
  explicit FenceFirst(Space exec) : exec_(std::move(exec)) { exec_.fence("sagmal::timer start"); }
  void fence() const { exec_.fence("sagmal::timer stop"); }

 private:
  Space exec_;
};

}  // namespace detail

// The first line of a Kokkos kernel (10.6). The constructor calls
// exec.fence() and then starts the KernelTimer. The destructor calls
// exec.fence() before the KernelTimer stops. Thus one record and one nesting
// rule serve the two forms. std::logic_error outside a run (D20 of step 6).
template <class Space>
class DeviceKernelTimer : private detail::FenceFirst<Space> {
 public:
  explicit DeviceKernelTimer(const Space& exec) : detail::FenceFirst<Space>(exec) {}
  ~DeviceKernelTimer() { this->fence(); }
  DeviceKernelTimer(const DeviceKernelTimer&) = delete;
  DeviceKernelTimer& operator=(const DeviceKernelTimer&) = delete;
  DeviceKernelTimer(DeviceKernelTimer&&) = delete;
  DeviceKernelTimer& operator=(DeviceKernelTimer&&) = delete;

 private:
  KernelTimer timer_;
};

// Measures one phase of a Kokkos graph algorithm (10.6; ADR-004, point 12),
// with the fences of DeviceKernelTimer around a PhaseTimer. It throws the
// errors of PhaseTimer.
template <class Space>
class DevicePhaseTimer : private detail::FenceFirst<Space> {
 public:
  DevicePhaseTimer(const Space& exec, RunContext& ctx, std::string_view phase)
      : detail::FenceFirst<Space>(exec), timer_(ctx, phase) {}
  ~DevicePhaseTimer() { this->fence(); }
  DevicePhaseTimer(const DevicePhaseTimer&) = delete;
  DevicePhaseTimer& operator=(const DevicePhaseTimer&) = delete;
  DevicePhaseTimer(DevicePhaseTimer&&) = delete;
  DevicePhaseTimer& operator=(DevicePhaseTimer&&) = delete;

 private:
  PhaseTimer timer_;
};

}  // namespace sagmal
