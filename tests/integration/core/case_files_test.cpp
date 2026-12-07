// Tests of the files of the small kernel cases with real files in a
// temporary folder (docs/architecture.md, 13.21): case matrices and vector
// files through the file system adapters.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/core/types.hpp"
#include "support/temp_dir.hpp"

namespace sagmal {
namespace {

TEST(CaseFiles, MatrixWithCrlfFromDisk) {
  const testing::TempDir dir;
  const auto file = dir.write_file(
      "wide.mtx", "%%MatrixMarket matrix coordinate integer general\r\n3 7 2\r\n1 7 3\r\n3 1 1024");
  const FileSystemOpener opener;
  const auto in = opener.open(file);
  const CsrMatrix<weight_t> matrix = read_matrix_market_matrix(*in, display_name(file));
  EXPECT_EQ(matrix.rows(), 3);
  EXPECT_EQ(matrix.cols(), 7);
  EXPECT_EQ(matrix.entries(), 2);
}

TEST(CaseFiles, VectorFileThroughResultFilesAndBack) {
  const testing::TempDir dir;
  FileSystemResultFiles files;
  const auto file = dir.path() / "spmv.main.seq.small.wide.min-second.random.txt";
  const std::vector<std::uint64_t> words{static_cast<std::uint64_t>(std::int64_t{-1073741824}), 0,
                                         2147483647};
  const std::vector<std::uint8_t> kept{0, 1, 0};
  {
    const auto out = files.create_part(file);
    write_vector_file(*out, VectorView{VectorKind::integer, words, kept}, display_name(file));
  }
  files.commit(file);
  EXPECT_EQ(testing::TempDir::read_file(file),
            "sagmal-vector 1 int 3\n0 -1073741824\n1 .\n2 2147483647\n");
  const FileSystemOpener opener;
  const auto in = opener.open(file);
  const VectorFile back = read_vector_file(*in, display_name(file), KeptValues::allow);
  EXPECT_EQ(back.words, words);
  EXPECT_EQ(back.kept, kept);
}

TEST(CaseFiles, BrokenVectorFileNamesFileWithoutFolder) {
  const testing::TempDir dir;
  const auto file = dir.write_file("x.txt", "sagmal-vector 1 real 2\n0 1\n");
  const FileSystemOpener opener;
  const auto in = opener.open(file);
  try {
    static_cast<void>(read_vector_file(*in, display_name(file), KeptValues::refuse));
    FAIL() << "no InputError";
  } catch (const InputError& error) {
    const std::string text = error.what();
    EXPECT_EQ(text, "x.txt:3: the file ends after 1 of 2 entries; index 1 is missing");
  }
}

}  // namespace
}  // namespace sagmal
