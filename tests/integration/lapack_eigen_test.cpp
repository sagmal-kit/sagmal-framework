// LAPACK in the build (docs/plan.md, sub-step 5.1): the two ways of the
// permitted list to solve a small symmetric eigenproblem of G6
// (task-assignment.md, section "Library functions"; docs/decisions.md,
// ADR-001, point 6):
// - KokkosLapack::svd. Kokkos Kernels has no own code for it. Without the
//   third-party library LAPACK, it throws an exception.
// - dstev of LAPACK, called directly. G6 uses it for the tridiagonal matrix
//   of Lanczos.
//
// The matrix is the Laplacian of the path with four vertices. It is
// tridiagonal, symmetric and positive semidefinite. Its eigenvalues are
// 2 - 2 cos(k pi / 4) for k = 0, 1, 2, 3. For such a matrix, the singular
// values are the eigenvalues.

#include <gtest/gtest.h>

#include <KokkosLapack_svd.hpp>
#include <Kokkos_Core.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

// dstev of LAPACK. The LAPACK of Ubuntu and of conda-forge is compiled with
// gfortran: the name has one underscore at the end, and each character
// argument has a hidden length argument at the end of the list.
extern "C" void dstev_(const char* jobz, const int* n, double* d, double* e, double* z,
                       const int* ldz, double* work, int* info, std::size_t jobz_length);

namespace {

// The size of the matrix, as an index and as an argument of LAPACK.
constexpr std::size_t n = 4;
constexpr int lapack_n = static_cast<int>(n);
constexpr double tolerance = 1e-12;

// The Laplacian of the path 0 - 1 - 2 - 3.
constexpr std::array<double, n> diagonal = {1.0, 2.0, 2.0, 1.0};
constexpr std::array<double, n - 1> off_diagonal = {-1.0, -1.0, -1.0};

// The eigenvalues in increasing order.
std::array<double, n> expected_eigenvalues() {
  std::array<double, n> eigenvalues{};
  for (std::size_t k = 0; k < n; ++k) {
    eigenvalues[k] = 2.0 - (2.0 * std::cos(static_cast<double>(k) * std::numbers::pi / n));
  }
  return eigenvalues;
}

double laplacian(std::size_t row, std::size_t col) {
  if (row == col) {
    return diagonal[row];
  }
  if (row == col + 1 || col == row + 1) {
    return off_diagonal[row < col ? row : col];
  }
  return 0.0;
}

TEST(LapackEigen, KokkosLapackSvdGivesTheEigenvalues) {
  using Matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::Serial>;
  using Vector = Kokkos::View<double*, Kokkos::LayoutLeft, Kokkos::Serial>;
  const Matrix a("a", n, n);
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      a(row, col) = laplacian(row, col);
    }
  }
  const Vector singular_values("singular_values", n);
  const Matrix u("u", n, n);
  const Matrix vt("vt", n, n);

  KokkosLapack::svd(Kokkos::Serial(), "A", "A", a, singular_values, u, vt);

  // svd gives the singular values in decreasing order.
  const std::array<double, n> expected = expected_eigenvalues();
  for (std::size_t k = 0; k < n; ++k) {
    EXPECT_NEAR(singular_values(k), expected[n - 1 - k], tolerance) << "k = " << k;
  }
}

TEST(LapackEigen, DstevGivesTheEigenvaluesAndEigenvectors) {
  std::array<double, n> d = diagonal;
  std::array<double, n - 1> e = off_diagonal;
  std::array<double, n * n> z{};  // column k: eigenvector k
  std::array<double, (2 * n) - 2> work{};
  int info = -1;

  dstev_("V", &lapack_n, d.data(), e.data(), z.data(), &lapack_n, work.data(), &info, 1);

  ASSERT_EQ(info, 0);
  const std::array<double, n> expected = expected_eigenvalues();
  for (std::size_t k = 0; k < n; ++k) {
    const double lambda = d[k];
    EXPECT_NEAR(lambda, expected[k], tolerance) << "k = " << k;
    // L z_k = lambda_k z_k, for each component.
    for (std::size_t row = 0; row < n; ++row) {
      double product = 0.0;
      for (std::size_t col = 0; col < n; ++col) {
        product += laplacian(row, col) * z[(k * n) + col];
      }
      EXPECT_NEAR(product, lambda * z[(k * n) + row], tolerance)
          << "k = " << k << ", row = " << row;
    }
  }
}

}  // namespace
