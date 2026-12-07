// The start and stop of Kokkos and the backends of the build
// (docs/architecture.md, 13.1).

#include "sagmal/device/internal/session.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/errors.hpp"

namespace sagmal {

namespace {

constexpr std::array backends_of_build{
#ifdef KOKKOS_ENABLE_SERIAL
    Backend::serial,
#endif
#ifdef KOKKOS_ENABLE_OPENMP
    Backend::openmp,
#endif
#ifdef KOKKOS_ENABLE_CUDA
    Backend::cuda,
#endif
};

#ifdef KOKKOS_ENABLE_CUDA
// "no GPU found" (13.1), before the start of Kokkos. Kokkos starts all
// backends of the build, so a build with Cuda needs a GPU also for Serial and
// OpenMP. Without a GPU, the CUDA runtime gives cudaErrorNoDevice.
void check_gpu_found() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status == cudaSuccess && count > 0) {
    return;
  }
  std::string message = "no GPU found";
  if (status != cudaSuccess) {
    message += std::string(" (CUDA: ") + cudaGetErrorString(status) + ")";
  }
  throw EnvironmentError(message +
                         "; a build with the backend Cuda needs a GPU for each Kokkos form; "
                         "for the CPU forms, use a build without Cuda (preset host-release)");
}
#endif

}  // namespace

std::span<const Backend> compiled_backends() noexcept { return backends_of_build; }

Backend default_backend() noexcept {
  using Space = Kokkos::DefaultExecutionSpace;
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
    return Backend::cuda;
  }
#endif
#ifdef KOKKOS_ENABLE_OPENMP
  if constexpr (std::is_same_v<Space, Kokkos::OpenMP>) {
    return Backend::openmp;
  }
#endif
  return Backend::serial;
}

bool backend_compiled(Backend backend) noexcept {
  return backend == Backend::automatic ||
         std::find(backends_of_build.begin(), backends_of_build.end(), backend) !=
             backends_of_build.end();
}

void throw_backend_missing(Backend backend) {
  std::string message =
      "the backend " + std::string(backend_name(backend)) + " is not in this build; this build has";
  for (std::size_t k = 0; k < backends_of_build.size(); ++k) {
    message += k == 0 ? " " : ", ";
    message += backend_name(backends_of_build[k]);
  }
  throw EnvironmentError(message);
}

KokkosSession::KokkosSession(Backend backend, std::optional<int> threads)
    : backend_(backend == Backend::automatic ? default_backend() : backend) {
  // The backend check comes before the start, so a test can check this
  // error without a start of Kokkos.
  if (!backend_compiled(backend_)) {
    throw_backend_missing(backend_);
  }
  if (Kokkos::is_initialized() || Kokkos::is_finalized()) {
    throw std::logic_error(
        "Kokkos started before in this process; a process has at most one "
        "KokkosSession");
  }
#ifdef KOKKOS_ENABLE_CUDA
  check_gpu_found();
#endif
  Kokkos::InitializationSettings settings;
  if (threads.has_value()) {
    settings.set_num_threads(*threads);
  }
  // The Kokkos warnings have no marker (rules/layer-0/terminal-output.md).
  // The worker prints its own [WARN] for more threads than cores (13.9).
  settings.set_disable_warnings(true);
  try {
    Kokkos::initialize(settings);
  } catch (const std::exception& error) {
    throw EnvironmentError(std::string("Kokkos did not start: ") + error.what());
  }
  switch (backend_) {
#ifdef KOKKOS_ENABLE_OPENMP
    case Backend::openmp:
      threads_ = Kokkos::OpenMP().concurrency();
      break;
#endif
#ifdef KOKKOS_ENABLE_CUDA
    case Backend::cuda:
      // No thread count (13.7). The device column gets the GPU name.
      device_ = Kokkos::Cuda().cuda_device_prop().name;
      break;
#endif
    case Backend::serial:
      threads_ = 1;
      break;
    default:
      break;
  }
}

KokkosSession::~KokkosSession() { Kokkos::finalize(); }

Backend KokkosSession::backend() const noexcept { return backend_; }

std::optional<int> KokkosSession::threads() const { return threads_; }

std::string KokkosSession::device() const { return device_; }

}  // namespace sagmal
