// Tests of KokkosSession (docs/architecture.md, 13.1). Kokkos starts at most
// once in a process, so only one test starts it. The program has its own
// main from GoogleTest, which does not start Kokkos.

#include "sagmal/device/internal/session.hpp"

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <optional>
#include <stdexcept>
#include <string>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/errors.hpp"

namespace sagmal {
namespace {

TEST(KokkosSession, BackendListNeedsNoStart) {
  EXPECT_FALSE(compiled_backends().empty());
  EXPECT_NE(default_backend(), Backend::automatic);
  EXPECT_FALSE(Kokkos::is_initialized());
}

#ifndef KOKKOS_ENABLE_CUDA
TEST(KokkosSession, MissingBackendBeforeStart) {
  try {
    const KokkosSession session(Backend::cuda, std::nullopt);
    FAIL() << "no EnvironmentError";
  } catch (const EnvironmentError& error) {
    std::string expected = "the backend Cuda is not in this build; this build has";
    bool first = true;
    for (const Backend backend : compiled_backends()) {
      expected += first ? " " : ", ";
      expected += backend_name(backend);
      first = false;
    }
    EXPECT_EQ(std::string(error.what()), expected);
  }
  EXPECT_FALSE(Kokkos::is_initialized());
}
#endif

// The one test that starts Kokkos. The default backend is Cuda in a build
// with Cuda (preset gpu-release), else a host backend.
TEST(KokkosSession, StartsOnceWithTheDefaultBackend) {
  {
    const KokkosSession session(Backend::automatic, 4);
    EXPECT_TRUE(Kokkos::is_initialized());
    EXPECT_EQ(session.backend(), default_backend());
    if (session.backend() == Backend::cuda) {
      EXPECT_EQ(session.threads(), std::nullopt);
      EXPECT_NE(session.device(), "");  // the GPU name
    } else {
      EXPECT_EQ(session.threads(), session.backend() == Backend::openmp ? 4 : 1);
      EXPECT_EQ(session.device(), "");
    }
  }
  EXPECT_FALSE(Kokkos::is_initialized());
  // Kokkos does not start again after its stop.
  EXPECT_THROW(KokkosSession(default_backend(), std::nullopt), std::logic_error);
}

}  // namespace
}  // namespace sagmal
