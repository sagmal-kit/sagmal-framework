#include "sagmal/core/internal/normal_form.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

namespace {

// The version word of graph_hash (docs/architecture.md, 12.6). A change of
// the hash raises it.
constexpr std::uint64_t graph_hash_version = 1;

std::size_t to_size(offset_t value) { return static_cast<std::size_t>(value); }

// The preconditions of normalize. The readers check them first, with lines.
void check_entry_list(const EntryList& list) {
  if (list.vertices < 0) {
    throw std::invalid_argument("normalize: the number of vertices is negative");
  }
  if (list.rows.size() != list.cols.size()) {
    throw std::invalid_argument("normalize: rows and cols have different sizes");
  }
  if (!list.values.empty() && list.values.size() != list.rows.size()) {
    throw std::invalid_argument("normalize: the number of values is not the number of entries");
  }
  for (std::size_t k = 0; k < list.rows.size(); ++k) {
    const index_t i = list.rows[k];
    const index_t j = list.cols[k];
    if (i < 0 || i >= list.vertices || j < 0 || j >= list.vertices) {
      throw std::invalid_argument("normalize: entry " + std::to_string(k) +
                                  " has an index outside [0, vertices)");
    }
    if (list.lower_triangle && i < j) {
      throw std::invalid_argument("normalize: entry " + std::to_string(k) +
                                  " is above the diagonal of a lower triangle");
    }
    if (!list.values.empty() && !std::isfinite(list.values[k])) {
      throw std::invalid_argument("normalize: value " + std::to_string(k) +
                                  " is not a finite number");
    }
  }
}

// Removes the self-loops and adds the mirror entries of a lower triangle.
// Returns the number of removed self-loops.
offset_t remove_loops_and_mirror(EntryList& list) {
  const bool has_values = !list.values.empty();
  std::size_t kept = 0;
  for (std::size_t k = 0; k < list.rows.size(); ++k) {
    if (list.rows[k] == list.cols[k]) {
      continue;
    }
    list.rows[kept] = list.rows[k];
    list.cols[kept] = list.cols[k];
    if (has_values) {
      list.values[kept] = list.values[k];
    }
    ++kept;
  }
  const auto self_loops = static_cast<offset_t>(list.rows.size() - kept);
  list.rows.resize(kept);
  list.cols.resize(kept);
  if (has_values) {
    list.values.resize(kept);
  }
  if (list.lower_triangle) {
    list.rows.reserve(2 * kept);
    list.cols.reserve(2 * kept);
    list.values.reserve(has_values ? 2 * kept : 0);
    for (std::size_t k = 0; k < kept; ++k) {
      list.rows.push_back(list.cols[k]);
      list.cols.push_back(list.rows[k]);
      if (has_values) {
        list.values.push_back(list.values[k]);
      }
    }
  }
  return self_loops;
}

// The CSR arrays of a normalization before the merge.
struct Sorted {
  std::vector<offset_t> row_ptr;
  std::vector<index_t> col_idx;
  std::vector<weight_t> values;
};

// A counting sort by row, then a sort of each row by column. Equal columns
// stay next to each other; the merge then takes the maximum, so their order
// does not matter.
Sorted sort_entries(const EntryList& list) {
  const auto n = static_cast<std::size_t>(list.vertices);
  const std::size_t entries = list.rows.size();
  const bool has_values = !list.values.empty();
  Sorted sorted;
  sorted.row_ptr.assign(n + 1, 0);
  for (const index_t i : list.rows) {
    ++sorted.row_ptr[static_cast<std::size_t>(i) + 1];
  }
  for (std::size_t i = 0; i < n; ++i) {
    sorted.row_ptr[i + 1] += sorted.row_ptr[i];
  }
  std::vector<offset_t> next(sorted.row_ptr.begin(), sorted.row_ptr.end() - 1);
  std::vector<std::pair<index_t, weight_t>> cells(entries);
  for (std::size_t k = 0; k < entries; ++k) {
    const auto row = static_cast<std::size_t>(list.rows[k]);
    cells[to_size(next[row]++)] = {list.cols[k], has_values ? list.values[k] : 0.0};
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto first = cells.begin() + sorted.row_ptr[i];
    const auto last = cells.begin() + sorted.row_ptr[i + 1];
    std::sort(first, last, [](const auto& a, const auto& b) { return a.first < b.first; });
  }
  sorted.col_idx.resize(entries);
  sorted.values.resize(has_values ? entries : 0);
  for (std::size_t k = 0; k < entries; ++k) {
    sorted.col_idx[k] = cells[k].first;
    if (has_values) {
      sorted.values[k] = cells[k].second;
    }
  }
  return sorted;
}

// Merges equal (row, column) pairs into one entry with the largest value.
// Returns the number of removed entries.
offset_t merge_duplicates(Sorted& sorted) {
  const bool has_values = !sorted.values.empty();
  const std::size_t rows = sorted.row_ptr.size() - 1;
  std::size_t out = 0;
  offset_t begin = 0;
  for (std::size_t i = 0; i < rows; ++i) {
    const offset_t end = sorted.row_ptr[i + 1];
    const std::size_t row_start = out;
    for (offset_t k = begin; k < end; ++k) {
      const std::size_t src = to_size(k);
      if (out > row_start && sorted.col_idx[out - 1] == sorted.col_idx[src]) {
        if (has_values) {
          sorted.values[out - 1] = std::max(sorted.values[out - 1], sorted.values[src]);
        }
        continue;
      }
      sorted.col_idx[out] = sorted.col_idx[src];
      if (has_values) {
        sorted.values[out] = sorted.values[src];
      }
      ++out;
    }
    begin = end;
    sorted.row_ptr[i + 1] = static_cast<offset_t>(out);
  }
  const auto merged = static_cast<offset_t>(sorted.col_idx.size() - out);
  sorted.col_idx.resize(out);
  if (has_values) {
    sorted.values.resize(out);
  }
  return merged;
}

// The transpose of a square pattern with values, by a counting sort over the
// columns. The rows of the result are sorted, because the loop visits the
// rows of the input in order. Internal only: the framework supplies no
// transpose of its own (ADR-010, point 7).
Sorted transpose(const NormalForm& form) {
  const auto& a = form.structure;
  const auto n = static_cast<std::size_t>(a.rows());
  const auto row_ptr = a.row_ptr();
  const auto col_idx = a.col_idx();
  const bool has_values = !form.values.empty();
  Sorted t;
  t.row_ptr.assign(n + 1, 0);
  for (const index_t j : col_idx) {
    ++t.row_ptr[static_cast<std::size_t>(j) + 1];
  }
  for (std::size_t j = 0; j < n; ++j) {
    t.row_ptr[j + 1] += t.row_ptr[j];
  }
  std::vector<offset_t> next(t.row_ptr.begin(), t.row_ptr.end() - 1);
  t.col_idx.resize(col_idx.size());
  t.values.resize(has_values ? col_idx.size() : 0);
  for (std::size_t i = 0; i < n; ++i) {
    for (auto k = to_size(row_ptr[i]); k < to_size(row_ptr[i + 1]); ++k) {
      const auto j = static_cast<std::size_t>(col_idx[k]);
      const std::size_t slot = to_size(next[j]++);
      t.col_idx[slot] = static_cast<index_t>(i);
      if (has_values) {
        t.values[slot] = form.values[k];
      }
    }
  }
  return t;
}

// The value k, or 0 for a pattern.
weight_t value_at(const std::vector<weight_t>& values, std::size_t k) {
  return values.empty() ? 0.0 : values[k];
}

// Appends one entry to `out`. A pattern gets no value.
void emit(Sorted& out, bool has_values, index_t column, weight_t value) {
  out.col_idx.push_back(column);
  if (has_values) {
    out.values.push_back(value);
  }
}

// Merges row i of A with row i of its transpose t into `out`. A missing
// reverse arc gets the same value and counts in `added`. Two arcs with
// different values both get the larger value; `unequal` counts the edge once,
// at i < j.
void merge_with_transpose_row(const NormalForm& form, const Sorted& t, std::size_t i, Sorted& out,
                              Corrections& corrections) {
  const bool has_values = !form.values.empty();
  const auto a_ptr = form.structure.row_ptr();
  const auto a_col = form.structure.col_idx();
  std::size_t p = to_size(a_ptr[i]);
  const std::size_t p_end = to_size(a_ptr[i + 1]);
  std::size_t q = to_size(t.row_ptr[i]);
  const std::size_t q_end = to_size(t.row_ptr[i + 1]);
  while (p < p_end || q < q_end) {
    const index_t column_a = p < p_end ? a_col[p] : std::numeric_limits<index_t>::max();
    const index_t column_t = q < q_end ? t.col_idx[q] : std::numeric_limits<index_t>::max();
    if (column_a < column_t) {
      emit(out, has_values, column_a, value_at(form.values, p));  // the reverse arc comes in row j
      ++p;
    } else if (column_t < column_a) {
      emit(out, has_values, column_t, value_at(t.values, q));  // a missing arc: added
      ++corrections.added;
      ++q;
    } else {
      const weight_t va = value_at(form.values, p);
      const weight_t vt = value_at(t.values, q);
      if (va != vt && static_cast<std::size_t>(column_a) > i) {
        ++corrections.unequal;
      }
      emit(out, has_values, column_a, std::max(va, vt));
      ++p;
      ++q;
    }
  }
}

}  // namespace

std::string weight_error(double value) {
  // The comparisons are false for NaN, so NaN also gets the message.
  const bool in_range = value >= 1.0 && value <= static_cast<double>(max_weight);
  if (in_range && std::trunc(value) == value) {
    return {};
  }
  return "weight " + text::format_real(value) + " is not an integer from 1 to " +
         text::format_int(max_weight);
}

NormalizeResult normalize(EntryList list) {
  check_entry_list(list);
  NormalizeResult result;
  result.corrections.self_loops = remove_loops_and_mirror(list);
  Sorted sorted = sort_entries(list);
  result.corrections.merged = merge_duplicates(sorted);
  result.form.structure = CsrMatrix<pattern_t>(
      list.vertices, list.vertices, std::move(sorted.row_ptr), std::move(sorted.col_idx));
  result.form.values = std::move(sorted.values);
  return result;
}

NormalizeResult make_undirected(const NormalForm& form) {
  const auto& a = form.structure;
  if (a.rows() != a.cols()) {
    throw std::invalid_argument("make_undirected: the matrix is not square");
  }
  const Sorted t = transpose(form);
  const auto n = static_cast<std::size_t>(a.rows());
  NormalizeResult result;
  Sorted out;
  out.row_ptr.assign(n + 1, 0);
  out.col_idx.reserve(a.col_idx().size());
  out.values.reserve(form.values.size());
  for (std::size_t i = 0; i < n; ++i) {
    merge_with_transpose_row(form, t, i, out, result.corrections);
    out.row_ptr[i + 1] = static_cast<offset_t>(out.col_idx.size());
  }
  result.form.structure =
      CsrMatrix<pattern_t>(a.rows(), a.cols(), std::move(out.row_ptr), std::move(out.col_idx));
  result.form.values = std::move(out.values);
  return result;
}

bool is_symmetric(const CsrMatrix<pattern_t>& structure, std::span<const weight_t> values) {
  const auto entries = static_cast<std::size_t>(structure.entries());
  if (!values.empty() && values.size() != entries) {
    throw std::invalid_argument("is_symmetric: the number of values is not the number of entries");
  }
  if (structure.rows() != structure.cols()) {
    return false;
  }
  // One pass over the entries, with one cursor for each row. The columns of
  // each row are sorted. We visit the rows in ascending order, so the mirror
  // (j, i) of an entry (i, j) must be the first entry of row j that no earlier
  // entry has matched. cursor[j] is that entry.
  const auto row_ptr = structure.row_ptr();
  const auto col_idx = structure.col_idx();
  const auto n = static_cast<std::size_t>(structure.rows());
  std::vector<std::size_t> cursor(n);
  for (std::size_t j = 0; j < n; ++j) {
    cursor[j] = to_size(row_ptr[j]);
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (auto k = to_size(row_ptr[i]); k < to_size(row_ptr[i + 1]); ++k) {
      const auto j = static_cast<std::size_t>(col_idx[k]);
      const std::size_t mirror = cursor[j];
      if (mirror == to_size(row_ptr[j + 1]) || static_cast<std::size_t>(col_idx[mirror]) != i) {
        return false;
      }
      if (!values.empty() && values[k] != values[mirror]) {
        return false;
      }
      cursor[j] = mirror + 1;
    }
  }
  return true;
}

std::uint64_t graph_hash(const CsrMatrix<pattern_t>& structure,
                         std::span<const weight_t> values) noexcept {
  Hash64 hash(hash_domain::graph);
  hash.add(graph_hash_version);
  hash.add(static_cast<std::uint64_t>(structure.rows()));
  hash.add(static_cast<std::uint64_t>(structure.cols()));
  hash.add(static_cast<std::uint64_t>(structure.entries()));
  hash.add(values.empty() ? 0U : 1U);
  for (const offset_t p : structure.row_ptr()) {
    hash.add(static_cast<std::uint64_t>(p));
  }
  for (const index_t c : structure.col_idx()) {
    hash.add(static_cast<std::uint64_t>(c));
  }
  for (const weight_t v : values) {
    hash.add(canonical_bits(v));
  }
  return hash.value();
}

std::uint64_t matrix_hash(const CsrMatrix<weight_t>& matrix) {
  const CsrMatrix<pattern_t> structure(
      matrix.rows(), matrix.cols(),
      std::vector<offset_t>(matrix.row_ptr().begin(), matrix.row_ptr().end()),
      std::vector<index_t>(matrix.col_idx().begin(), matrix.col_idx().end()));
  return graph_hash(structure, matrix.values());
}

}  // namespace sagmal
