// The reader of the small public K1 cases (docs/architecture.md, 13.20 to
// 13.22): the index cases.txt and the files of one case. No Kokkos.

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/internal/case_index.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"

namespace sagmal::spmv {

// The folder of the K1 cases inside the small-case folder (13.20).
inline constexpr std::string_view small_case_folder = "spmv";
// The message of a missing case folder (13.22), shared with K2
// (case_index.hpp; architecture 15.1.3, DC9.1-8).
using kernels::missing_cases_message;

// One line of the index (13.21).
struct SmallCaseLine {
  std::string key;                            // <input>/<p_semiring>/<p_mask>
  std::string semiring;                       // p_semiring
  std::string mask;                           // p_mask
  std::filesystem::path matrix, x, expected;  // relative to the case folder
  std::filesystem::path mask_file;            // empty for '-'
};

struct SmallCaseIndex {
  std::uint64_t seed = 1;  // line 3
  std::vector<SmallCaseLine> cases;
};

// Reads <folder>/cases.txt through the opener. InputError for a broken
// index, and InputError(cases.txt, missing_cases_message) if the file does
// not exist; IoError if the file cannot be read.
[[nodiscard]] SmallCaseIndex read_small_case_index(const InputOpener& files,
                                                   const std::filesystem::path& folder);

// The files of one case, checked against each other (13.21).
struct SmallCaseData {
  CsrMatrix<weight_t> matrix;
  std::vector<std::uint64_t> x;         // x_kind_of(semiring) words for each column
  std::vector<mask_t> mask;             // empty for the mask "none"
  std::vector<std::uint64_t> expected;  // semiring.words words for each row; 0 for '.'
};

// Reads the files of one line of the index. InputError: a broken file, a
// kind or a length that does not fit the semiring or the matrix, an index
// value outside the range of index_t, or a '.' row of the expected file that
// is not exactly a row with mask 0. IoError if a file cannot be read.
[[nodiscard]] SmallCaseData read_small_case(const InputOpener& files,
                                            const std::filesystem::path& folder,
                                            const SmallCaseLine& line);

}  // namespace sagmal::spmv
