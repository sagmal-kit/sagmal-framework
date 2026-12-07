// The start and stop of Kokkos, and the backends of the build
// (docs/architecture.md, 13.1).

#pragma once

#include <Kokkos_Core.hpp>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "sagmal/core/internal/defaults.hpp"

namespace sagmal {

// One for each Kokkos worker; RAII. Kokkos starts at most once in a process,
// also not again after its stop, so a process holds at most one session in
// its lifetime. A test program with the flag KOKKOS makes none, because its
// main already started Kokkos.
class KokkosSession {
 public:
  // Starts Kokkos with the backend and the thread count. Backend::automatic
  // means default_backend(). EnvironmentError if the backend is not in the
  // build (before a start of Kokkos) or if Kokkos does not start.
  // std::logic_error if Kokkos started before in this process.
  KokkosSession(Backend backend, std::optional<int> threads);
  ~KokkosSession();  // Kokkos::finalize
  KokkosSession(const KokkosSession&) = delete;
  KokkosSession& operator=(const KokkosSession&) = delete;
  KokkosSession(KokkosSession&&) = delete;
  KokkosSession& operator=(KokkosSession&&) = delete;

  [[nodiscard]] Backend backend() const noexcept;    // never Backend::automatic
  [[nodiscard]] std::optional<int> threads() const;  // real number; 1 for Serial; empty for Cuda
  [[nodiscard]] std::string device() const;          // empty on the host; the GPU name for Cuda

 private:
  Backend backend_;
  std::optional<int> threads_;
  std::string device_;
};

// The backends of the build, from KOKKOS_ENABLE_*, in the order Serial,
// OpenMP, Cuda. Compile-time data: no start of Kokkos.
[[nodiscard]] std::span<const Backend> compiled_backends() noexcept;
// The backend of Kokkos::DefaultExecutionSpace. Compile-time data.
[[nodiscard]] Backend default_backend() noexcept;
// True if the build has the backend. Backend::automatic is always true.
[[nodiscard]] bool backend_compiled(Backend backend) noexcept;
// Throws EnvironmentError("the backend Cuda is not in this build; this build
// has Serial, OpenMP").
[[noreturn]] void throw_backend_missing(Backend backend);

// Calls f.template operator()<Space>() with the execution space of the
// backend, and returns its result. EnvironmentError for a backend that the
// build does not have, and for Backend::automatic.
template <class F>
decltype(auto) for_backend(Backend b, F&& f) {
  switch (b) {
#ifdef KOKKOS_ENABLE_SERIAL
    case Backend::serial:
      return std::forward<F>(f).template operator()<Kokkos::Serial>();
#endif
#ifdef KOKKOS_ENABLE_OPENMP
    case Backend::openmp:
      return std::forward<F>(f).template operator()<Kokkos::OpenMP>();
#endif
#ifdef KOKKOS_ENABLE_CUDA
    case Backend::cuda:
      return std::forward<F>(f).template operator()<Kokkos::Cuda>();
#endif
    default:
      throw_backend_missing(b);
  }
}

}  // namespace sagmal
