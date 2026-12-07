// Kokkos Kernels in the build (docs/plan.md, sub-step 5.1): the transposes of
// Kokkos Kernels accept the Views of a matrix of a Kokkos form
// (docs/architecture.md, 10.2) and give the correct result on each backend of
// the build. The kernel K2 can call them for the column order of B
// (docs/decisions.md, ADR-010, point 7). transpose_matrix is for a matrix
// with values, transpose_graph for a pattern matrix.
//
// The types index_t and offset_t are copies of the types of 10.2. The
// framework gets them in step 6.

#include <gtest/gtest.h>

#include <KokkosSparse_Utils.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {

using index_t = std::int32_t;
using offset_t = std::int64_t;

// A matrix in CSR form on the host. A pattern matrix has no values.
struct HostCsr {
  index_t rows = 0;
  index_t cols = 0;
  std::vector<offset_t> row_ptr;
  std::vector<index_t> col_idx;
  std::vector<double> values;
};

// 3 rows, 4 columns. Row 1 and column 3 are empty:
//   row 0: (0, 1.0) (2, 2.0)
//   row 1:
//   row 2: (0, 3.0) (1, 4.0) (2, 5.0)
HostCsr example_matrix() {
  return HostCsr{3, 4, {0, 2, 2, 5}, {0, 2, 0, 1, 2}, {1.0, 2.0, 3.0, 4.0, 5.0}};
}

// The transpose of example_matrix(): 4 rows, 3 columns.
//   row 0: (0, 1.0) (2, 3.0)
//   row 1: (2, 4.0)
//   row 2: (0, 2.0) (2, 5.0)
//   row 3:
HostCsr expected_transpose() {
  return HostCsr{4, 3, {0, 2, 3, 5, 5}, {0, 2, 2, 0, 2}, {1.0, 3.0, 4.0, 2.0, 5.0}};
}

// The entries of each row as (column, value) pairs, sorted by the column.
// With more than one thread, the order of the entries in a row of the
// transpose can change from run to run. A pattern matrix gets the value 0.
std::vector<std::vector<std::pair<index_t, double>>> sorted_rows(const HostCsr& matrix) {
  std::vector<std::vector<std::pair<index_t, double>>> rows(static_cast<std::size_t>(matrix.rows));
  for (std::size_t row = 0; row < rows.size(); ++row) {
    for (auto k = static_cast<std::size_t>(matrix.row_ptr[row]);
         k < static_cast<std::size_t>(matrix.row_ptr[row + 1]); ++k) {
      rows[row].emplace_back(matrix.col_idx[k], matrix.values.empty() ? 0.0 : matrix.values[k]);
    }
    std::sort(rows[row].begin(), rows[row].end());
  }
  return rows;
}

template <class T, class Space>
Kokkos::View<T*, Space> to_device(const std::vector<T>& host, const std::string& label) {
  const Kokkos::View<T*, Space> device(label, host.size());
  const auto mirror = Kokkos::create_mirror_view(device);
  std::copy(host.begin(), host.end(), mirror.data());
  Kokkos::deep_copy(device, mirror);
  return device;
}

template <class T, class Space>
std::vector<T> to_host(const Kokkos::View<T*, Space>& device) {
  const auto mirror = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), device);
  return std::vector<T>(mirror.data(), mirror.data() + mirror.extent(0));
}

// The input Views have const values, as the Views of DeviceCsr (10.2).
template <class Space>
HostCsr transpose_with_values(const HostCsr& matrix) {
  using RowPtr = Kokkos::View<const offset_t*, Space>;
  using ColIdx = Kokkos::View<const index_t*, Space>;
  using Values = Kokkos::View<const double*, Space>;
  using OutRowPtr = Kokkos::View<offset_t*, Space>;
  using OutColIdx = Kokkos::View<index_t*, Space>;
  using OutValues = Kokkos::View<double*, Space>;

  const RowPtr row_ptr = to_device<offset_t, Space>(matrix.row_ptr, "row_ptr");
  const ColIdx col_idx = to_device<index_t, Space>(matrix.col_idx, "col_idx");
  const Values values = to_device<double, Space>(matrix.values, "values");
  // transpose_matrix needs a row_ptr with the value 0. A new View has it.
  const OutRowPtr t_row_ptr("t_row_ptr", static_cast<std::size_t>(matrix.cols) + 1);
  const OutColIdx t_col_idx("t_col_idx", matrix.col_idx.size());
  const OutValues t_values("t_values", matrix.values.size());

  KokkosSparse::Impl::transpose_matrix<RowPtr, ColIdx, Values, OutRowPtr, OutColIdx, OutValues,
                                       OutRowPtr, Space>(matrix.rows, matrix.cols, row_ptr, col_idx,
                                                         values, t_row_ptr, t_col_idx, t_values);
  return HostCsr{matrix.cols, matrix.rows, to_host(t_row_ptr), to_host(t_col_idx),
                 to_host(t_values)};
}

// A pattern matrix: DeviceCsr<pattern_t, Space> has no values (10.2).
template <class Space>
HostCsr transpose_pattern(const HostCsr& matrix) {
  using RowPtr = Kokkos::View<const offset_t*, Space>;
  using ColIdx = Kokkos::View<const index_t*, Space>;
  using OutRowPtr = Kokkos::View<offset_t*, Space>;
  using OutColIdx = Kokkos::View<index_t*, Space>;

  const RowPtr row_ptr = to_device<offset_t, Space>(matrix.row_ptr, "row_ptr");
  const ColIdx col_idx = to_device<index_t, Space>(matrix.col_idx, "col_idx");
  // transpose_graph needs a row_ptr with the value 0. A new View has it.
  const OutRowPtr t_row_ptr("t_row_ptr", static_cast<std::size_t>(matrix.cols) + 1);
  const OutColIdx t_col_idx("t_col_idx", matrix.col_idx.size());

  KokkosSparse::Impl::transpose_graph<RowPtr, ColIdx, OutRowPtr, OutColIdx, OutRowPtr, Space>(
      matrix.rows, matrix.cols, row_ptr, col_idx, t_row_ptr, t_col_idx);
  return HostCsr{matrix.cols, matrix.rows, to_host(t_row_ptr), to_host(t_col_idx), {}};
}

// The tests run on each backend of the build.
#if defined(KOKKOS_ENABLE_OPENMP) && defined(KOKKOS_ENABLE_CUDA)
using Spaces = ::testing::Types<Kokkos::Serial, Kokkos::OpenMP, Kokkos::Cuda>;
#elif defined(KOKKOS_ENABLE_OPENMP)
using Spaces = ::testing::Types<Kokkos::Serial, Kokkos::OpenMP>;
#elif defined(KOKKOS_ENABLE_CUDA)
using Spaces = ::testing::Types<Kokkos::Serial, Kokkos::Cuda>;
#else
using Spaces = ::testing::Types<Kokkos::Serial>;
#endif

// Names the tests after the backend, for example ".../Serial".
struct SpaceName {
  template <class Space>
  static std::string GetName(int /*index*/) {
    return Space::name();
  }
};

template <class Space>
class KokkosKernelsTranspose : public ::testing::Test {};
TYPED_TEST_SUITE(KokkosKernelsTranspose, Spaces, SpaceName);

TYPED_TEST(KokkosKernelsTranspose, MatrixWithValues) {
  const HostCsr transpose = transpose_with_values<TypeParam>(example_matrix());
  const HostCsr expected = expected_transpose();
  EXPECT_EQ(transpose.rows, expected.rows);
  EXPECT_EQ(transpose.cols, expected.cols);
  EXPECT_EQ(transpose.row_ptr, expected.row_ptr);
  EXPECT_EQ(sorted_rows(transpose), sorted_rows(expected));
}

TYPED_TEST(KokkosKernelsTranspose, PatternMatrix) {
  HostCsr pattern = example_matrix();
  pattern.values.clear();
  HostCsr expected = expected_transpose();
  expected.values.clear();

  const HostCsr transpose = transpose_pattern<TypeParam>(pattern);
  EXPECT_EQ(transpose.row_ptr, expected.row_ptr);
  EXPECT_EQ(sorted_rows(transpose), sorted_rows(expected));
}

}  // namespace
