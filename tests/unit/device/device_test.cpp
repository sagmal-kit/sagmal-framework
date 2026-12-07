// Tests of the module device: the device matrix, the transfers, the device
// timers and for_backend (docs/architecture.md, 13.1 and 13.2). The main of
// this program starts Kokkos (flag KOKKOS), so no test makes a
// KokkosSession.

#include "sagmal/device/device.hpp"

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/timing.hpp"
#include "sagmal/core/run_context.hpp"
#include "sagmal/core/timer.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/device/internal/transfer.hpp"

namespace sagmal {
namespace {

using Host = Kokkos::DefaultHostExecutionSpace;

// 3 x 4: row 0 {1: 2.0, 3: 5.0}, row 1 empty, row 2 {0: 7.0}.
CsrMatrix<weight_t> small_matrix() {
  return CsrMatrix<weight_t>(3, 4, {0, 2, 2, 3}, {1, 3, 0}, {2.0, 5.0, 7.0});
}

template <class T, class Space>
std::vector<T> host_copy(const Space& exec, Kokkos::View<const T*, Space> device) {
  std::vector<T> host(device.extent(0));
  to_host(exec, device, std::span<T>(host));
  return host;
}

// The sum of view.value(k) over all entries, in a parallel loop of the
// backend. A free function, because a lambda for a GPU cannot be in a
// private member function such as the body of a test.
template <class Space>
double parallel_sum_of_values(const Space& exec, const DeviceCsr<weight_t, Space>& view) {
  double sum = 0.0;
  Kokkos::parallel_reduce(
      Kokkos::RangePolicy<Space>(exec, 0, view.entries()),
      KOKKOS_LAMBDA(const offset_t k, double& partial) { partial += view.value(k); }, sum);
  return sum;
}

TEST(DeviceMatrix, CopiesTheArrays) {
  const Host exec;
  const auto matrix = small_matrix();
  const DeviceMatrix<weight_t, Host> device(exec, matrix.view());
  const DeviceCsr<weight_t, Host> view = device.view();
  EXPECT_EQ(view.rows, 3);
  EXPECT_EQ(view.cols, 4);
  EXPECT_EQ(view.entries(), 3);
  EXPECT_EQ(host_copy(exec, view.row_ptr), (std::vector<offset_t>{0, 2, 2, 3}));
  EXPECT_EQ(host_copy(exec, view.col_idx), (std::vector<index_t>{1, 3, 0}));
  EXPECT_EQ(host_copy(exec, view.values), (std::vector<weight_t>{2.0, 5.0, 7.0}));
  // value(k) inside a parallel loop of the backend.
  EXPECT_EQ(parallel_sum_of_values(exec, view), 14.0);
}

TEST(DeviceMatrix, PatternHasNoValues) {
  const Host exec;
  const CsrMatrix<pattern_t> pattern(2, 2, {0, 1, 2}, {1, 0});
  const DeviceMatrix<pattern_t, Host> device(exec, pattern.view());
  const DeviceCsr<pattern_t, Host> view = device.view();
  EXPECT_EQ(view.entries(), 2);
  EXPECT_EQ(host_copy(exec, view.col_idx), (std::vector<index_t>{1, 0}));
  static_cast<void>(view.value(0));
}

TEST(DeviceMatrix, EmptyMatrix) {
  const Host exec;
  const CsrMatrix<weight_t> empty;
  const DeviceMatrix<weight_t, Host> device(exec, empty.view());
  EXPECT_EQ(device.view().rows, 0);
  EXPECT_EQ(device.view().entries(), 0);
  EXPECT_EQ(host_copy(exec, device.view().row_ptr), (std::vector<offset_t>{0}));
}

TEST(Transfer, RoundTripAndSizeCheck) {
  const Host exec;
  const std::vector<std::int64_t> values{-3, 0, 9, 1};
  const auto device = to_device(exec, std::span<const std::int64_t>(values));
  EXPECT_EQ(device.extent(0), 4U);
  std::vector<std::int64_t> back(4);
  to_host(exec, device, std::span<std::int64_t>(back));
  EXPECT_EQ(back, values);
  std::vector<std::int64_t> wrong(3);
  EXPECT_THROW(to_host(exec, device, std::span<std::int64_t>(wrong)), std::invalid_argument);
  const auto none = to_device(exec, std::span<const std::int64_t>());
  EXPECT_EQ(none.extent(0), 0U);
}

TEST(Backends, CompiledAndDefault) {
  const auto backends = compiled_backends();
  ASSERT_FALSE(backends.empty());
  EXPECT_NE(std::find(backends.begin(), backends.end(), default_backend()), backends.end());
  EXPECT_NE(default_backend(), Backend::automatic);
  EXPECT_TRUE(backend_compiled(Backend::automatic));
  for (const Backend backend : backends) {
    EXPECT_TRUE(backend_compiled(backend));
  }
#ifdef KOKKOS_ENABLE_OPENMP
  EXPECT_TRUE(backend_compiled(Backend::openmp));
#endif
#ifndef KOKKOS_ENABLE_CUDA
  EXPECT_FALSE(backend_compiled(Backend::cuda));
#endif
}

TEST(Backends, ForBackendGivesTheSpace) {
  for (const Backend backend : compiled_backends()) {
    const std::string name =
        for_backend(backend, []<class Space>() { return std::string(Space::name()); });
    EXPECT_EQ(name, std::string(backend_name(backend)));
  }
  EXPECT_THROW(static_cast<void>(for_backend(Backend::automatic, []<class Space>() { return 0; })),
               EnvironmentError);
#ifndef KOKKOS_ENABLE_CUDA
  try {
    static_cast<void>(for_backend(Backend::cuda, []<class Space>() { return 0; }));
    FAIL() << "no EnvironmentError";
  } catch (const EnvironmentError& error) {
    EXPECT_EQ(std::string(error.what())
                  .rfind("the backend Cuda is not in this build; this build has ", 0),
              0U);
  }
#endif
}

// --- Device timers (13.2) ----------------------------------------------

// The events of a fake execution space and a fake clock in one list, so a
// test sees the order of the fences and the clock reads.
struct Events {
  std::vector<std::string> list;
};

class RecordingClock final : public Clock {
 public:
  explicit RecordingClock(Events& events) : events_(&events) {}
  [[nodiscard]] std::chrono::nanoseconds now() const noexcept override {
    events_->list.emplace_back("now");
    time_ += std::chrono::nanoseconds(10);
    return time_;
  }

 private:
  Events* events_;
  mutable std::chrono::nanoseconds time_{0};
};

// The part of an execution space that the device timers use.
struct FakeSpace {
  Events* events;
  void fence(const std::string& /*label*/) const { events->list.emplace_back("fence"); }
};

TEST(DeviceTimers, FenceBeforeStartAndBeforeStop) {
  Events events;
  const RecordingClock clock(events);
  KernelRecord record;
  {
    const TimingScope scope(clock, record);
    {
      const DeviceKernelTimer<FakeSpace> timer(FakeSpace{&events});
      events.list.emplace_back("kernel");
    }
  }
  EXPECT_EQ(events.list, (std::vector<std::string>{"fence", "now", "kernel", "fence", "now"}));
  EXPECT_EQ(record.calls, 1);
  EXPECT_EQ(record.time, std::chrono::nanoseconds(10));
}

TEST(DeviceTimers, NestedCallCountsOnce) {
  Events events;
  const RecordingClock clock(events);
  KernelRecord record;
  {
    const TimingScope scope(clock, record);
    const DeviceKernelTimer<FakeSpace> outer(FakeSpace{&events});
    { const DeviceKernelTimer<FakeSpace> inner(FakeSpace{&events}); }
  }
  EXPECT_EQ(record.calls, 1);
}

TEST(DeviceTimers, RealSpaceCountsOneCall) {
  const Host exec;
  const SteadyClock clock{};
  KernelRecord record;
  {
    const TimingScope scope(clock, record);
    const DeviceKernelTimer timer(exec);  // the line of student code (10.4)
  }
  EXPECT_EQ(record.calls, 1);
}

TEST(DeviceTimers, OutsideARunIsLogicError) {
  Events events;
  EXPECT_THROW(DeviceKernelTimer<FakeSpace>{FakeSpace{&events}}, std::logic_error);
  // The fence came first (13.2).
  EXPECT_EQ(events.list, (std::vector<std::string>{"fence"}));
}

TEST(DeviceTimers, PhaseTimerWithFences) {
  Events events;
  const RecordingClock clock(events);
  RunContext ctx(1, clock);
  {
    const DevicePhaseTimer<FakeSpace> phase(FakeSpace{&events}, ctx, "extraction");
    events.list.emplace_back("work");
  }
  EXPECT_EQ(events.list, (std::vector<std::string>{"fence", "now", "work", "fence", "now"}));
  const auto& phases = RunContextAccess::phases(ctx);
  ASSERT_EQ(phases.size(), 1U);
  EXPECT_EQ(phases[0].name, "extraction");
  EXPECT_EQ(phases[0].time, std::chrono::nanoseconds(10));
  EXPECT_THROW((DevicePhaseTimer<FakeSpace>{FakeSpace{&events}, ctx, "Bad"}),
               std::invalid_argument);
}

}  // namespace
}  // namespace sagmal
