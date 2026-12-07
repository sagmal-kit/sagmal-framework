// The full-result file of one run (docs/architecture.md, 13.23): the name,
// the repetition rule and the write with its fail messages; the matrix
// overload of a K2 result (15.6.5).

#include "sagmal/registry/internal/result_file.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "support/fake_result_files.hpp"

namespace sagmal {
namespace {

// Keeps the fail messages; the write sends no other message.
class ErrorSink final : public RunSink {
 public:
  void identity(const InputIdentity& /*id*/, std::optional<int> /*threads*/,
                std::string_view /*device*/) override {}
  void begin(std::size_t /*run*/) override {}
  void row(std::size_t /*run*/, std::span<const CsvField> /*fields*/) override {}
  void warning(std::string_view /*message*/) override {}
  void error(std::string_view message) override { errors.emplace_back(message); }
  void stop(StopKind /*kind*/, std::string_view /*message*/) override {}
  void end() override {}

  std::vector<std::string> errors;
};

const std::string file_name = "cc.main.seq.path.graph.txt";

class WriteResultFile : public ::testing::Test {
 protected:
  bool write() {
    return write_result_file(files, sink, "out", file_name,
                             VectorView{VectorKind::integer, words, {}});
  }

  std::vector<std::uint64_t> words{0, 0, 2};
  testing::FakeResultFiles files;
  ErrorSink sink;
};

TEST(ResultFileName, ReplacesEachSlashOfTheCaseKey) {
  EXPECT_EQ(result_file_name("spmv", "main", "kokkos-OpenMP", "roadNet-CA", "plus-times/random"),
            "spmv.main.kokkos-OpenMP.roadNet-CA.plus-times.random.txt");
  EXPECT_EQ(result_file_name("fastsv", "main", "seq", "path", "graph"),
            "fastsv.main.seq.path.graph.txt");
}

TEST(ResultFileName, FormNames) {
  EXPECT_EQ(result_form_name(Mode::seq, Backend::openmp), "seq");
  EXPECT_EQ(result_form_name(Mode::kokkos, Backend::openmp), "kokkos-OpenMP");
  EXPECT_EQ(result_form_name(Mode::kokkos, Backend::cuda), "kokkos-Cuda");
}

TEST(ResultFileName, InputNames) {
  EXPECT_EQ(result_input_name(GraphIdentity{"data/roadNet-CA.mtx", SourceKind::file, "", 1}),
            "roadNet-CA");
  EXPECT_EQ(result_input_name(GraphIdentity{"path", SourceKind::generator, "n=10", 1}), "path");
}

TEST(ResultFileChoice, RepetitionZeroThenTheFirstFailedOne) {
  ResultFileChoice choice;
  EXPECT_TRUE(choice.wanted(0, false));
  choice.written(false);
  EXPECT_FALSE(choice.wanted(1, false));
  EXPECT_TRUE(choice.wanted(2, true));
  choice.written(true);
  EXPECT_FALSE(choice.wanted(3, true));
  EXPECT_FALSE(choice.wanted(4, false));
}

TEST(ResultFileChoice, AFailedRepetitionZeroIsTheOnlyFile) {
  ResultFileChoice choice;
  EXPECT_TRUE(choice.wanted(0, true));
  choice.written(true);
  EXPECT_FALSE(choice.wanted(1, true));
}

TEST_F(WriteResultFile, CommitsTheVectorFile) {
  EXPECT_TRUE(write());
  EXPECT_TRUE(sink.errors.empty());
  ASSERT_EQ(files.files.count(file_name), 1U);
  const std::string& text = files.files[file_name];
  EXPECT_EQ(text.substr(0, text.find('\n')), "sagmal-vector 1 int 3");
  EXPECT_TRUE(files.discarded.empty());
}

TEST_F(WriteResultFile, NoSpaceGivesOneMessageAndNoFile) {
  files.free = 10;
  EXPECT_FALSE(write());
  ASSERT_EQ(sink.errors.size(), 1U);
  EXPECT_EQ(sink.errors[0], "not enough space for the result file " + file_name + " (about 1 MB)");
  EXPECT_TRUE(files.files.empty());
  EXPECT_TRUE(files.parts.empty());
}

// Each failure names the file once, then the reason of the IoError (13.23).
TEST_F(WriteResultFile, CreateFailureDiscardsThePart) {
  files.fail_create = true;
  EXPECT_FALSE(write());
  ASSERT_EQ(sink.errors.size(), 1U);
  EXPECT_EQ(sink.errors[0], "cannot write the result file " + file_name + ": cannot open the file");
  EXPECT_EQ(files.discarded, std::vector<std::string>{file_name});
}

TEST_F(WriteResultFile, StreamFailureDiscardsThePart) {
  files.fail_stream = true;
  EXPECT_FALSE(write());
  ASSERT_EQ(sink.errors.size(), 1U);
  EXPECT_EQ(sink.errors[0],
            "cannot write the result file " + file_name + ": cannot write the file");
  EXPECT_TRUE(files.files.empty());
  EXPECT_FALSE(files.discarded.empty());
}

TEST_F(WriteResultFile, CommitFailureDiscardsThePart) {
  files.fail_commit = true;
  EXPECT_FALSE(write());
  ASSERT_EQ(sink.errors.size(), 1U);
  EXPECT_EQ(sink.errors[0],
            "cannot write the result file " + file_name + ": cannot rename the file");
  EXPECT_TRUE(files.files.empty());
  EXPECT_FALSE(files.discarded.empty());
}

TEST_F(WriteResultFile, FreeSpaceFailureGivesOneMessage) {
  files.fail_free = true;
  EXPECT_FALSE(write());
  ASSERT_EQ(sink.errors.size(), 1U);
  EXPECT_EQ(sink.errors[0], "cannot write the result file " + file_name +
                                ": cannot read the free space of the folder");
}

// The matrix overload: a K2 result in the matrix file (15.6.5).
class WriteMatrixResultFile : public ::testing::Test {
 protected:
  [[nodiscard]] MatrixView view() const {
    return MatrixView{VectorKind::real, 2, 3, row_ptr, col_idx, words, {}};
  }
  bool write() { return write_result_file(files, sink, "out", name, view()); }
  [[nodiscard]] std::string expected_text() const {
    std::ostringstream out;
    write_matrix_file(out, view(), name);
    return out.str();
  }

  const std::string name = "spgemm.main.seq.roadNet-CA.plus-second.none.txt";
  std::vector<offset_t> row_ptr{0, 2, 3};
  std::vector<index_t> col_idx{0, 2, 1};
  std::vector<std::uint64_t> words{canonical_bits(1.5), canonical_bits(-2.0), canonical_bits(4.0)};
  testing::FakeResultFiles files;
  ErrorSink sink;
};

TEST_F(WriteMatrixResultFile, CommitsTheMatrixFileThroughThePart) {
  EXPECT_TRUE(write());
  EXPECT_TRUE(sink.errors.empty());
  ASSERT_EQ(files.files.count(name), 1U);
  EXPECT_EQ(files.files[name], expected_text());
  EXPECT_EQ(files.files[name].substr(0, files.files[name].find('\n')), "sagmal-matrix 1 real 2 3");
  EXPECT_EQ(files.committed, std::vector<std::string>{name});  // <name>.part, then renamed
  EXPECT_TRUE(files.discarded.empty());
}

// The space check uses the exact size of the file, not an upper limit.
TEST_F(WriteMatrixResultFile, SpaceCheckUsesTheExactSize) {
  const std::uint64_t size = matrix_file_size(view());
  ASSERT_EQ(size, expected_text().size());
  files.free = size;
  EXPECT_TRUE(write());
  EXPECT_TRUE(sink.errors.empty());

  testing::FakeResultFiles small;
  small.free = size - 1;
  EXPECT_FALSE(write_result_file(small, sink, "out", name, view()));
  ASSERT_EQ(sink.errors.size(), 1U);
  EXPECT_EQ(sink.errors[0], "not enough space for the result file " + name + " (about 1 MB)");
  EXPECT_TRUE(small.files.empty());
  EXPECT_TRUE(small.parts.empty());
}

TEST_F(WriteMatrixResultFile, CommitFailureDiscardsThePart) {
  files.fail_commit = true;
  EXPECT_FALSE(write());
  ASSERT_EQ(sink.errors.size(), 1U);
  EXPECT_EQ(sink.errors[0], "cannot write the result file " + name + ": cannot rename the file");
  EXPECT_TRUE(files.files.empty());
  EXPECT_EQ(files.discarded, std::vector<std::string>{name});
}

}  // namespace
}  // namespace sagmal
