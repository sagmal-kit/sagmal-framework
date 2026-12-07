// The reader of the small public K2 cases (docs/architecture.md, 15.6.1 to
// 15.6.3): the K2 fields of the index cases.txt and the files of one case.
// Lines 1 to 3 and the line, path and key rules are those of case_index.hpp.
// No Kokkos.

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::spgemm {

// The folder of the K2 cases inside the small-case folder (15.6.3).
inline constexpr std::string_view small_case_folder = "spgemm";

// One line of the index (15.6.3), eight fields:
// <key> <p_semiring> <p_mask> <a> <b> <mask or -> <expected> <products or ->
struct SmallCaseLine {
  std::string key;                       // <input>/<p_semiring>/<p_mask>
  std::string semiring;                  // p_semiring
  std::string mask;                      // p_mask
  std::filesystem::path a, b, expected;  // relative to the case folder; b is a when B is A
  std::filesystem::path mask_file;       // empty for '-'
  std::optional<offset_t> products;      // the masked products (DC9.1-1); no value for '-'
};

struct SmallCaseIndex {
  std::uint64_t seed = 1;  // line 3
  std::vector<SmallCaseLine> cases;
};

// Reads <folder>/cases.txt through the opener, with the refusals of 15.6.3.
// InputError for a broken index, and InputError(cases.txt,
// missing_cases_message) if the file does not exist; IoError if the file
// cannot be read. A message about a file names "<key>: <file name>".
[[nodiscard]] SmallCaseIndex read_small_case_index(const InputOpener& files,
                                                   const std::filesystem::path& folder);

// The files of one case, checked against each other (15.6.3).
struct SmallCaseData {
  CsrMatrix<weight_t> a;
  CsrMatrix<weight_t> b;
  std::optional<CsrMatrix<pattern_t>> mask;  // no value for the mask "none"
  // The expected C, with the kind of the semiring: with a mask, one entry for
  // each entry of the mask, in the same order.
  MatrixFile expected;
};

// Reads the files of one line of the index. InputError: a broken file, a
// size or a kind that does not fit (15.6.3). IoError if a file cannot be
// read.
[[nodiscard]] SmallCaseData read_small_case(const InputOpener& files,
                                            const std::filesystem::path& folder,
                                            const SmallCaseLine& line);

}  // namespace sagmal::spgemm
