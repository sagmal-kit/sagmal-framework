// A CSR matrix that owns its arrays and checks its structure
// (docs/decisions.md, ADR-002, point 2; docs/architecture.md, 10.1).

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// The array of a CSR matrix that holds the first wrong element.
enum class CsrArray : std::uint8_t { dimensions, row_ptr, col_idx, values };

struct CsrDefect {
  std::string message;  // for example "row 3: column 7 is not larger than column 7 before it"
  CsrArray array = CsrArray::dimensions;
  std::int64_t position = 0;  // index of the first wrong element in that array
};

// The first broken rule of a CSR matrix, or no value (the normal state: no
// defect). The rules, in this order:
// 1. rows >= 0 and cols >= 0;
// 2. row_ptr has rows + 1 elements;
// 3. row_ptr[0] == 0;
// 4. row_ptr does not decrease;
// 5. row_ptr[rows] == col_idx.size();
// 6. each column is in [0, cols);
// 7. the columns of each row ascend strictly;
// 8. values_size is 0 (a matrix without values) or col_idx.size().
[[nodiscard]] std::optional<CsrDefect> find_csr_defect(std::int64_t rows, std::int64_t cols,
                                                       std::span<const offset_t> row_ptr,
                                                       std::span<const index_t> col_idx,
                                                       std::int64_t values_size);

// A CSR matrix on the host. It does not change after construction. A
// matrix need not be square.
template <class V>
class CsrMatrix {
  static_assert(std::is_trivially_copyable_v<V>,
                "the value type of a CsrMatrix must be trivially copyable");

 public:
  // 0 x 0, row_ptr = {0}.
  CsrMatrix() : row_ptr_(1, 0) {}

  // std::invalid_argument with the defect text if the structure is broken,
  // or if the number of values is not the number of entries.
  CsrMatrix(index_t rows, index_t cols, std::vector<offset_t> row_ptr, std::vector<index_t> col_idx,
            std::vector<V> values)
    requires(!std::is_same_v<V, pattern_t>)
      : rows_(rows),
        cols_(cols),
        row_ptr_(std::move(row_ptr)),
        col_idx_(std::move(col_idx)),
        values_(std::move(values)) {
    check(static_cast<std::int64_t>(values_.size()));
    if (values_.size() != col_idx_.size()) {
      throw std::invalid_argument("a matrix with values needs one value for each entry: " +
                                  std::to_string(col_idx_.size()) + " entries, " +
                                  std::to_string(values_.size()) + " values");
    }
  }

  // std::invalid_argument with the defect text if the structure is broken.
  CsrMatrix(index_t rows, index_t cols, std::vector<offset_t> row_ptr, std::vector<index_t> col_idx)
    requires std::is_same_v<V, pattern_t>
      : rows_(rows), cols_(cols), row_ptr_(std::move(row_ptr)), col_idx_(std::move(col_idx)) {
    check(0);
  }

  [[nodiscard]] index_t rows() const noexcept { return rows_; }
  [[nodiscard]] index_t cols() const noexcept { return cols_; }
  [[nodiscard]] offset_t entries() const noexcept { return static_cast<offset_t>(col_idx_.size()); }
  [[nodiscard]] std::span<const offset_t> row_ptr() const noexcept { return row_ptr_; }
  [[nodiscard]] std::span<const index_t> col_idx() const noexcept { return col_idx_; }
  [[nodiscard]] std::span<const V> values() const noexcept
    requires(!std::is_same_v<V, pattern_t>)
  {
    return values_;
  }

  // A view of the arrays. No copy.
  [[nodiscard]] CsrView<V> view() const noexcept {
    if constexpr (std::is_same_v<V, pattern_t>) {
      return CsrView<V>{rows_, cols_, row_ptr_, col_idx_};
    } else {
      return CsrView<V>{rows_, cols_, row_ptr_, col_idx_, values_};
    }
  }

 private:
  void check(std::int64_t values_size) const {
    if (auto defect = find_csr_defect(rows_, cols_, row_ptr_, col_idx_, values_size)) {
      throw std::invalid_argument(defect->message);
    }
  }

  index_t rows_ = 0;
  index_t cols_ = 0;
  std::vector<offset_t> row_ptr_;
  std::vector<index_t> col_idx_;
  std::vector<V> values_;  // empty for pattern_t
};

}  // namespace sagmal
