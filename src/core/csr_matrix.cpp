#include "sagmal/core/internal/csr_matrix.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

#include "sagmal/core/types.hpp"

namespace sagmal {

namespace {

std::string str(std::int64_t value) { return std::to_string(value); }

// Rules 1 and 2: the dimensions and the size of row_ptr.
std::optional<CsrDefect> dimension_defect(std::int64_t rows, std::int64_t cols,
                                          std::size_t row_ptr_size) {
  if (rows < 0) {
    return CsrDefect{"rows " + str(rows) + " is negative", CsrArray::dimensions, 0};
  }
  if (cols < 0) {
    return CsrDefect{"cols " + str(cols) + " is negative", CsrArray::dimensions, 0};
  }
  const auto needed = static_cast<std::uint64_t>(rows) + 1U;
  if (static_cast<std::uint64_t>(row_ptr_size) != needed) {
    const std::uint64_t first_wrong = std::min<std::uint64_t>(row_ptr_size, needed);
    return CsrDefect{"row_ptr has " + std::to_string(row_ptr_size) +
                         " elements; rows + 1 = " + std::to_string(needed) + " are needed",
                     CsrArray::row_ptr, static_cast<std::int64_t>(first_wrong)};
  }
  return std::nullopt;
}

// Rules 3, 4 and 5: the values of row_ptr.
std::optional<CsrDefect> row_ptr_defect(std::span<const offset_t> row_ptr, std::size_t entries) {
  if (row_ptr[0] != 0) {
    return CsrDefect{"row_ptr[0] is " + str(row_ptr[0]) + ", not 0", CsrArray::row_ptr, 0};
  }
  for (std::size_t i = 1; i < row_ptr.size(); ++i) {
    if (row_ptr[i] < row_ptr[i - 1]) {
      return CsrDefect{"row_ptr decreases at index " + std::to_string(i) + ": " + str(row_ptr[i]) +
                           " after " + str(row_ptr[i - 1]),
                       CsrArray::row_ptr, static_cast<std::int64_t>(i)};
    }
  }
  const std::size_t last = row_ptr.size() - 1;
  if (row_ptr[last] != static_cast<offset_t>(entries)) {
    return CsrDefect{"row_ptr[" + std::to_string(last) + "] is " + str(row_ptr[last]) +
                         ", but col_idx has " + std::to_string(entries) + " entries",
                     CsrArray::row_ptr, static_cast<std::int64_t>(last)};
  }
  return std::nullopt;
}

// Rules 6 and 7: the columns of each row.
std::optional<CsrDefect> col_idx_defect(std::int64_t cols, std::span<const offset_t> row_ptr,
                                        std::span<const index_t> col_idx) {
  for (std::size_t i = 0; i + 1 < row_ptr.size(); ++i) {
    const auto begin = static_cast<std::size_t>(row_ptr[i]);
    const auto end = static_cast<std::size_t>(row_ptr[i + 1]);
    for (std::size_t k = begin; k < end; ++k) {
      const index_t column = col_idx[k];
      if (column < 0 || column >= cols) {
        return CsrDefect{"row " + std::to_string(i) + ": column " + str(column) +
                             " is not in [0, " + str(cols) + ")",
                         CsrArray::col_idx, static_cast<std::int64_t>(k)};
      }
      if (k > begin && column <= col_idx[k - 1]) {
        return CsrDefect{"row " + std::to_string(i) + ": column " + str(column) +
                             " is not larger than column " + str(col_idx[k - 1]) + " before it",
                         CsrArray::col_idx, static_cast<std::int64_t>(k)};
      }
    }
  }
  return std::nullopt;
}

}  // namespace

std::optional<CsrDefect> find_csr_defect(std::int64_t rows, std::int64_t cols,
                                         std::span<const offset_t> row_ptr,
                                         std::span<const index_t> col_idx,
                                         std::int64_t values_size) {
  if (auto defect = dimension_defect(rows, cols, row_ptr.size())) {
    return defect;
  }
  if (auto defect = row_ptr_defect(row_ptr, col_idx.size())) {
    return defect;
  }
  if (auto defect = col_idx_defect(cols, row_ptr, col_idx)) {
    return defect;
  }
  const auto entries = static_cast<std::int64_t>(col_idx.size());
  if (values_size != 0 && values_size != entries) {
    return CsrDefect{
        "values has " + str(values_size) + " elements; 0 or " + str(entries) + " are needed",
        CsrArray::values, std::max<std::int64_t>(std::min(values_size, entries), 0)};
  }
  return std::nullopt;
}

}  // namespace sagmal
