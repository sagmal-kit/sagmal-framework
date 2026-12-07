// The full-result file of one run (docs/architecture.md, 13.23): its name,
// the repetition that gets it, and its write through the adapter
// ResultFiles. The drivers of all parts use it. No Kokkos.

#pragma once

#include <filesystem>
#include <string>
#include <string_view>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/registry/internal/driver.hpp"

namespace sagmal {

// "seq" or "kokkos-<backend>", for example "kokkos-OpenMP" (13.23).
[[nodiscard]] std::string result_form_name(Mode mode, Backend backend);

// The <input> of the file name: the graph file name without its folder and
// extension, or the generator name (13.23). The small cases use "small".
[[nodiscard]] std::string result_input_name(const GraphIdentity& graph);

// "<part>.<variant>.<form>.<input>.<case>.txt", with each '/' of the case key
// replaced by '.' (13.23).
[[nodiscard]] std::string result_file_name(std::string_view part, std::string_view variant,
                                           std::string_view form, std::string_view input,
                                           std::string_view case_key);

// The file name of a run of this worker: the part, the variant and the form
// come from context.row.
[[nodiscard]] std::string result_file_name(const WorkerContext& context, std::string_view input,
                                           std::string_view case_key);

// The repetition rule of 13.23 for one case: repetition 0 gets the file,
// and the first failed repetition replaces it once. Thus the worker writes
// at most two files for one case.
class ResultFileChoice {
 public:
  // True if the run gets the file. The caller then writes the file and
  // calls written.
  [[nodiscard]] bool wanted(int repetition, bool failed) const noexcept;
  void written(bool failed) noexcept;

 private:
  bool failed_written_ = false;
};

// Writes <folder>/<name> through <name>.part and a rename (13.23). Before the
// write it compares vector_file_size_limit with the free space. A failure
// never throws and never changes a row: it calls sink.error once with "not
// enough space for the result file <name> (about 140 MB)" or "cannot write
// the result file <name>: <reason>", and discards the .part file. Returns
// true if the file is complete.
[[nodiscard]] bool write_result_file(ResultFiles& files, RunSink& sink,
                                     const std::filesystem::path& folder, const std::string& name,
                                     const VectorView& values);

// The same for a K2 result in the matrix file (architecture 15.6.5): the
// space check compares the exact size (matrix_file_size) with the free
// space. The two overloads share the space check and the .part sequence.
[[nodiscard]] bool write_result_file(ResultFiles& files, RunSink& sink,
                                     const std::filesystem::path& folder, const std::string& name,
                                     const MatrixView& matrix);

}  // namespace sagmal
