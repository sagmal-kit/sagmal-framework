// Unit tests of the clock, the timers and the run context (docs/architecture.md, 10.6 and 10.8).

#include "sagmal/core/timer.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/timing.hpp"
#include "sagmal/core/run_context.hpp"
#include "support/fake_clock.hpp"

namespace {

using namespace std::chrono_literals;
using sagmal::KernelRecord;
using sagmal::KernelTimer;
using sagmal::PhaseTimer;
using sagmal::RunContext;
using sagmal::RunContextAccess;
using sagmal::TimingScope;
using sagmal::testing::FakeClock;

template <typename T>
constexpr bool fixed_in_place = !std::is_copy_constructible_v<T> && !std::is_copy_assignable_v<T> &&
                                !std::is_move_constructible_v<T> && !std::is_move_assignable_v<T>;

static_assert(fixed_in_place<KernelTimer>);
static_assert(fixed_in_place<PhaseTimer>);
static_assert(fixed_in_place<RunContext>);
static_assert(fixed_in_place<TimingScope>);

// A kernel of the test: it advances the clock by `step`.
void kernel(FakeClock& clock, std::chrono::nanoseconds step) {
  const KernelTimer timer;
  clock.advance(step);
}

TEST(SteadyClock, DoesNotGoBack) {
  const sagmal::SteadyClock clock;
  auto previous = clock.now();
  for (int i = 0; i < 1000; ++i) {
    const auto current = clock.now();
    EXPECT_GE(current, previous);
    previous = current;
  }
}

TEST(TimingScope, SecondScopeThrows) {
  const FakeClock clock;
  KernelRecord first;
  KernelRecord second;
  const TimingScope scope(clock, first);
  EXPECT_THROW(TimingScope(clock, second), std::logic_error);
}

TEST(TimingScope, ClearsOnDestruction) {
  const FakeClock clock;
  KernelRecord record;
  { const TimingScope scope(clock, record); }
  EXPECT_THROW(KernelTimer{}, std::logic_error);
  const TimingScope again(clock, record);
  EXPECT_NO_THROW(KernelTimer{});
}

TEST(KernelTimer, WithoutScopeThrows) {
  try {
    const KernelTimer timer;
    FAIL() << "no logic_error";
  } catch (const std::logic_error& error) {
    EXPECT_NE(std::string(error.what()).find("no run is active on this thread"), std::string::npos);
  }
}

TEST(KernelTimer, OneCallAddsIntervalAndCount) {
  FakeClock clock;
  KernelRecord record;
  const TimingScope scope(clock, record);
  kernel(clock, 5ns);
  EXPECT_EQ(record.time, 5ns);
  EXPECT_EQ(record.calls, 1);
  clock.advance(100ns);
  kernel(clock, 7ns);
  EXPECT_EQ(record.time, 12ns);
  EXPECT_EQ(record.calls, 2);
  EXPECT_EQ(record.depth, 0);
}

TEST(KernelTimer, NestedCountsOnceWithOuterInterval) {
  FakeClock clock;
  KernelRecord record;
  const TimingScope scope(clock, record);
  {
    const KernelTimer outer;
    clock.advance(3ns);
    kernel(clock, 4ns);
    clock.advance(2ns);
    EXPECT_EQ(record.calls, 0);
  }
  EXPECT_EQ(record.time, 9ns);
  EXPECT_EQ(record.calls, 1);
}

TEST(KernelTimer, RecordsIntervalWhenKernelThrows) {
  FakeClock clock;
  KernelRecord record;
  const TimingScope scope(clock, record);
  EXPECT_THROW(
      {
        const KernelTimer timer;
        clock.advance(6ns);
        throw std::runtime_error("kernel failed");
      },
      std::runtime_error);
  EXPECT_EQ(record.time, 6ns);
  EXPECT_EQ(record.calls, 1);
  EXPECT_EQ(record.depth, 0);
}

TEST(PhaseTimer, AddsToPhase) {
  FakeClock clock;
  RunContext ctx(1, clock);
  {
    const PhaseTimer phase(ctx, "build");
    clock.advance(10ns);
    ASSERT_EQ(RunContextAccess::phases(ctx).size(), 1U);
    EXPECT_TRUE(RunContextAccess::phases(ctx)[0].open);
  }
  const auto& phases = RunContextAccess::phases(ctx);
  ASSERT_EQ(phases.size(), 1U);
  EXPECT_EQ(phases[0].name, "build");
  EXPECT_EQ(phases[0].time, 10ns);
  EXPECT_FALSE(phases[0].open);
}

TEST(PhaseTimer, SamePhaseTwiceAddsUp) {
  FakeClock clock;
  RunContext ctx(1, clock);
  for (int i = 0; i < 2; ++i) {
    const PhaseTimer phase(ctx, "sweep");
    clock.advance(4ns);
  }
  const auto& phases = RunContextAccess::phases(ctx);
  ASSERT_EQ(phases.size(), 1U);
  EXPECT_EQ(phases[0].time, 8ns);
}

TEST(PhaseTimer, SamePhaseNestedThrows) {
  const FakeClock clock;
  RunContext ctx(1, clock);
  const PhaseTimer phase(ctx, "sweep");
  EXPECT_THROW(PhaseTimer(ctx, "sweep"), std::logic_error);
  EXPECT_TRUE(RunContextAccess::phases(ctx)[0].open);
}

TEST(PhaseTimer, DifferentPhasesNest) {
  FakeClock clock;
  RunContext ctx(1, clock);
  {
    const PhaseTimer outer(ctx, "outer");
    clock.advance(1ns);
    {
      const PhaseTimer inner(ctx, "inner");
      clock.advance(2ns);
    }
    clock.advance(3ns);
  }
  const auto& phases = RunContextAccess::phases(ctx);
  ASSERT_EQ(phases.size(), 2U);
  EXPECT_EQ(phases[0].name, "outer");
  EXPECT_EQ(phases[0].time, 6ns);
  EXPECT_EQ(phases[1].name, "inner");
  EXPECT_EQ(phases[1].time, 2ns);
}

TEST(PhaseTimer, BadNameThrows) {
  const FakeClock clock;
  RunContext ctx(1, clock);
  for (const char* name : {"", "Build", "1st", "a-b", "abcdefghijklmnopqrstuvwxyz0123456"}) {
    EXPECT_THROW(PhaseTimer(ctx, name), std::invalid_argument) << name;
  }
  EXPECT_TRUE(RunContextAccess::phases(ctx).empty());
}

TEST(PhaseTimer, KernelInsidePhaseCountsInBoth) {
  FakeClock clock;
  KernelRecord record;
  const TimingScope scope(clock, record);
  RunContext ctx(1, clock);
  {
    const PhaseTimer phase(ctx, "solve");
    clock.advance(1ns);
    kernel(clock, 5ns);
  }
  EXPECT_EQ(record.time, 5ns);
  EXPECT_EQ(record.calls, 1);
  EXPECT_EQ(RunContextAccess::phases(ctx)[0].time, 6ns);
}

TEST(RunContext, SeedIsGiven) {
  const FakeClock clock;
  const RunContext ctx(18446744073709551615ULL, clock);
  EXPECT_EQ(ctx.seed(), 18446744073709551615ULL);
}

TEST(RunContext, CountAddsAndKeepsOrder) {
  const FakeClock clock;
  RunContext ctx(1, clock);
  ctx.count("rounds", 2);
  ctx.count("edges", 10);
  ctx.count("rounds", 3);
  ctx.count("edges", -4);
  const auto& counters = RunContextAccess::counters(ctx);
  ASSERT_EQ(counters.size(), 2U);
  EXPECT_EQ(counters[0].name, "rounds");
  EXPECT_EQ(counters[0].value, 5);
  EXPECT_EQ(counters[1].name, "edges");
  EXPECT_EQ(counters[1].value, 6);
}

TEST(RunContext, ReservedAndBadNamesThrow) {
  const FakeClock clock;
  RunContext ctx(1, clock);
  EXPECT_THROW(ctx.count("kernel_calls", 1), std::invalid_argument);
  EXPECT_THROW(ctx.count("", 1), std::invalid_argument);
  EXPECT_THROW(ctx.count("Rounds", 1), std::invalid_argument);
  EXPECT_THROW(ctx.count("a b", 1), std::invalid_argument);
  EXPECT_TRUE(RunContextAccess::counters(ctx).empty());
}

TEST(RunContext, CountOverflowThrows) {
  const FakeClock clock;
  RunContext ctx(1, clock);
  ctx.count("big", std::numeric_limits<std::int64_t>::max());
  EXPECT_THROW(ctx.count("big", 1), std::overflow_error);
  EXPECT_EQ(RunContextAccess::counters(ctx)[0].value, std::numeric_limits<std::int64_t>::max());
  ctx.count("small", std::numeric_limits<std::int64_t>::min());
  EXPECT_THROW(ctx.count("small", -1), std::overflow_error);
  ctx.count("small", 1);
  EXPECT_EQ(RunContextAccess::counters(ctx)[1].value, std::numeric_limits<std::int64_t>::min() + 1);
}

}  // namespace
