// Facts of the host for the rows and the messages of the runner
// (docs/architecture.md, 13.7 and 13.8; plan, step 8, DC8-1).

#pragma once

#include <optional>
#include <string>

#include "sagmal/core/internal/input.hpp"

namespace sagmal {

// The column cpu (13.7): the first "model name" of /proc/cpuinfo, read
// through the opener; "unknown" if the file or the line is absent.
[[nodiscard]] std::string cpu_model(const InputOpener& files);

// The CPU share of the container (step 8, DC8-1): quota / period of the
// cgroup v2 file /sys/fs/cgroup/cpu.max, rounded up. Empty if the file is
// absent or cannot be read, and for "max" (no limit).
[[nodiscard]] std::optional<int> cpu_share(const InputOpener& files);

// The thread count that the worker gives Kokkos (DC8-1): the value of
// --threads; else empty if OMP_NUM_THREADS is set; else the CPU share if it
// is smaller than the logical CPUs; else empty, and Kokkos selects.
[[nodiscard]] std::optional<int> start_threads(std::optional<int> requested,
                                               bool omp_num_threads_set, std::optional<int> share,
                                               unsigned logical_cpus);

// The CPUs that threads can use: the smaller of the logical CPUs and the CPU
// share. 0 if neither is known.
[[nodiscard]] unsigned usable_cpus(unsigned logical_cpus, std::optional<int> share);

// "signal 11 (SIGSEGV)"; "signal 77" for a signal without a known name
// (13.8).
[[nodiscard]] std::string signal_text(int signal);

}  // namespace sagmal
