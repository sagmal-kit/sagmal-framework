// The facts of the host that set the thread count (plan, step 8, DC8-1):
// the CPU share of the container and the thread rule of the worker.

#include "runner/host.hpp"

#include <gtest/gtest.h>

#include <optional>

#include "support/memory_opener.hpp"

namespace sagmal {
namespace {

std::optional<int> share_of(const char* content) {
  testing::MemoryOpener files;
  files.add_file("/sys/fs/cgroup/cpu.max", content);
  return cpu_share(files);
}

TEST(CpuShare, QuotaOverPeriodRoundedUp) {
  EXPECT_EQ(share_of("800000 100000\n"), 8);
  EXPECT_EQ(share_of("150000 100000\n"), 2);
  EXPECT_EQ(share_of("50000 100000"), 1);
}

TEST(CpuShare, NoLimitOrNoFileGivesNothing) {
  EXPECT_EQ(share_of("max 100000\n"), std::nullopt);
  const testing::MemoryOpener none{};
  EXPECT_EQ(cpu_share(none), std::nullopt);
}

TEST(CpuShare, BrokenFileGivesNothing) {
  EXPECT_EQ(share_of(""), std::nullopt);
  EXPECT_EQ(share_of("800000\n"), std::nullopt);
  EXPECT_EQ(share_of("0 100000\n"), std::nullopt);
  EXPECT_EQ(share_of("800000 0\n"), std::nullopt);
  EXPECT_EQ(share_of("-5 100000\n"), std::nullopt);
  EXPECT_EQ(share_of("8e5 100000\n"), std::nullopt);
}

TEST(StartThreads, OptionThreadsComesFirst) {
  EXPECT_EQ(start_threads(16, true, 8, 128), 16);
  EXPECT_EQ(start_threads(2, false, 8, 128), 2);
}

TEST(StartThreads, OmpNumThreadsLetsKokkosSelect) {
  EXPECT_EQ(start_threads(std::nullopt, true, 8, 128), std::nullopt);
}

TEST(StartThreads, ShareBelowTheLogicalCpusLimitsTheThreads) {
  EXPECT_EQ(start_threads(std::nullopt, false, 8, 128), 8);
  EXPECT_EQ(start_threads(std::nullopt, false, 8, 0), 8);
}

TEST(StartThreads, NoSmallerShareLetsKokkosSelect) {
  EXPECT_EQ(start_threads(std::nullopt, false, 128, 128), std::nullopt);
  EXPECT_EQ(start_threads(std::nullopt, false, 200, 128), std::nullopt);
  EXPECT_EQ(start_threads(std::nullopt, false, std::nullopt, 128), std::nullopt);
}

TEST(UsableCpus, SmallerOfShareAndLogicalCpus) {
  EXPECT_EQ(usable_cpus(128, 8), 8U);
  EXPECT_EQ(usable_cpus(4, 8), 4U);
  EXPECT_EQ(usable_cpus(128, std::nullopt), 128U);
  EXPECT_EQ(usable_cpus(0, 8), 8U);
  EXPECT_EQ(usable_cpus(0, std::nullopt), 0U);
}

}  // namespace
}  // namespace sagmal
