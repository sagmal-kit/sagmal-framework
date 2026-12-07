// The index of the small kernel cases, cases.txt, as far as K1 and K2 share
// it (docs/architecture.md, 13.21, DI 22 and 15.6.3): lines 1 to 3 for a
// given part, and the line, path and key rules of the case lines. Each part
// reads and checks its own fields. No Kokkos.

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <istream>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal::kernels {

// The file name of the index in the folder of a part (13.21).
inline constexpr std::string_view case_index_name = "cases.txt";
// The message of a missing case folder (13.22). It names no path.
inline constexpr std::string_view missing_cases_message =
    "the small cases are not in the place of the build; build the runner again";
// The field of a case line without a file (no mask) or without a value.
inline constexpr std::string_view no_field = "-";

// True for a relative path with '/', without '..', '.', an empty part and a
// leading or trailing '/' (13.21).
[[nodiscard]] bool valid_case_path(std::string_view path) noexcept;

// The source of a message about a file of a case: "<key>: <file name>", the
// file name without its folder (13.13, DI 22).
[[nodiscard]] std::string case_source(std::string_view key, const std::filesystem::path& file);

// The reader of the index of one part. The constructor reads lines 1 to 3:
// "sagmal-cases 1", "part <part>", "seed <seed>". Then next_case() gives
// each case line; blank lines and comment lines are skipped. The messages
// name cases.txt and the line (the line rules of 12.2).
class CaseIndexReader {
 public:
  // Opens <folder>/cases.txt through the opener. InputError(cases.txt,
  // missing_cases_message) if the file does not exist; InputError for a
  // broken line 1 to 3; IoError if the file cannot be read.
  CaseIndexReader(const InputOpener& files, const std::filesystem::path& folder,
                  std::string_view part);

  [[nodiscard]] std::uint64_t seed() const noexcept { return seed_; }

  // The next case line. False at the end of the file.
  [[nodiscard]] bool next_case();

  // The fields of the current line.
  [[nodiscard]] const std::vector<std::string_view>& fields() const noexcept {
    return lines_.fields();
  }

  // Throws InputError(cases.txt, the current line, reason).
  [[noreturn]] void fail(const std::string& reason) const { lines_.fail(reason); }

  // The path of a file field. fail: "the <what> file '<field>' is not a
  // relative path with '/' and without '..'".
  [[nodiscard]] std::filesystem::path case_path(std::string_view field,
                                                std::string_view what) const;

  // fail unless the key is "<input>/<semiring>/<mask>" with a valid input
  // name: "the key '<key>' is not '<input>/<semiring>/<mask>'".
  void check_key(std::string_view key, std::string_view semiring, std::string_view mask) const;

  // fail if the key came before: "the key '<key>' occurs two times".
  void add_key(const std::string& key);

 private:
  std::unique_ptr<std::istream> in_;
  text::FieldLineReader lines_;
  std::uint64_t seed_ = 1;
  std::set<std::string, std::less<>> keys_;
};

}  // namespace sagmal::kernels
