// Integration tests of the graph reader on real files.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "sagmal/core/internal/csrbin.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "support/graph_properties.hpp"
#include "support/temp_dir.hpp"
#include "support/test_data.hpp"

namespace {

using sagmal::Direction;
using sagmal::GraphRequest;
using sagmal::LoadedGraph;
using sagmal::Weights;
using sagmal::testing::TempDir;

std::filesystem::path graph_file(const char* name) {
  return sagmal::testing::test_data_dir() / "graphs" / name;
}

struct Reading {
  sagmal::FileSystemOpener opener;
  std::ostringstream err;
  sagmal::Log log{err};
  sagmal::StandardGraphReader reader{opener, log};

  LoadedGraph read(const std::filesystem::path& file, Weights weights = Weights::none) const {
    return reader.read(GraphRequest{file, Direction::undirected, weights, 1});
  }
};

struct GoodFile {
  const char* file;
  Weights weights;
  sagmal::index_t vertices;
  sagmal::offset_t entries;
  sagmal::index_t components;
  bool has_weights;
  std::vector<std::string> warnings;
};

void PrintTo(const GoodFile& param, std::ostream* out) { *out << param.file; }

class GraphFilesGood : public ::testing::TestWithParam<GoodFile> {};

TEST_P(GraphFilesGood, ReadsGoodFiles) {
  const GoodFile& param = GetParam();
  const Reading reading;
  const LoadedGraph loaded = reading.read(graph_file(param.file), param.weights);
  EXPECT_EQ(loaded.identity.name, param.file);
  EXPECT_EQ(loaded.graph.vertices(), param.vertices);
  EXPECT_EQ(loaded.graph.entries(), param.entries);
  EXPECT_TRUE(loaded.graph.symmetric());
  EXPECT_EQ(sagmal::testing::count_components(loaded.graph.structure()), param.components);
  EXPECT_EQ(loaded.graph.has_weights(), param.has_weights);
  EXPECT_FALSE(loaded.weights_from_seed);
  EXPECT_EQ(reading.log.warnings(), param.warnings);
  if (std::string(param.file) == "triangle.mtx") {
    EXPECT_EQ(loaded.identity.hash, 0x1ffd722f18ffb733ULL);
  }
}

INSTANTIATE_TEST_SUITE_P(
    GraphFiles, GraphFilesGood,
    ::testing::Values(
        GoodFile{"triangle.mtx", Weights::none, 3, 6, 1, false, {}},
        GoodFile{"two_triangles.mtx", Weights::none, 6, 12, 2, false, {}},
        GoodFile{"integer_symmetric.mtx", Weights::file_or_seed, 4, 6, 1, true, {}},
        GoodFile{"negative_weight.mtx", Weights::none, 3, 4, 1, false, {}},
        GoodFile{"weighted_general.mtx",
                 Weights::file_or_seed,
                 4,
                 6,
                 1,
                 true,
                 {"graph 'weighted_general.mtx': 1 self-loops removed",
                  "graph 'weighted_general.mtx': 1 multiple arcs merged; each keeps the largest "
                  "weight",
                  "graph 'weighted_general.mtx': graph made symmetric; 2 arcs added",
                  "graph 'weighted_general.mtx': 1 edges had different weights in the two "
                  "directions; both arcs got the larger weight"}}),
    [](const auto& test_case) {
      const std::string name = test_case.param.file;
      return name.substr(0, name.find('.'));
    });

TEST(GraphFiles, IntegerWeightsAreKept) {
  const Reading reading;
  const LoadedGraph loaded =
      reading.read(graph_file("integer_symmetric.mtx"), Weights::file_or_seed);
  const auto weights = loaded.graph.weights();
  // Row 0: (0,1) = 1. Row 1: (1,0) = 1, (1,2) = 2. Row 2: 2, 3. Row 3: 3.
  const std::vector<double> expected{1, 1, 2, 2, 3, 3};
  EXPECT_TRUE(std::equal(weights.begin(), weights.end(), expected.begin(), expected.end()));
}

TEST(GraphFiles, NegativeWeightRefusedWithPositive) {
  const Reading reading;
  try {
    static_cast<void>(reading.read(graph_file("negative_weight.mtx"), Weights::file_or_seed));
    FAIL() << "no InputError";
  } catch (const sagmal::InputError& error) {
    EXPECT_EQ(error.kind(), sagmal::PositionKind::line);
    EXPECT_EQ(error.position(), 5U);
    EXPECT_EQ(std::string(error.what()).rfind("negative_weight.mtx:5: ", 0), 0U);
  }
}

TEST(GraphFiles, MtxAndCsrbinGiveSameGraph) {
  const TempDir dir;
  for (const char* name : {"triangle.mtx", "two_triangles.mtx", "weighted_general.mtx"}) {
    SCOPED_TRACE(name);
    std::ifstream in(graph_file(name), std::ios::binary);
    const sagmal::NormalizeResult base =
        sagmal::normalize(sagmal::read_matrix_market(in, name, sagmal::ValueCheck::finite));
    const auto binary = dir.path() / "copy.csrbin";
    {
      std::ofstream out(binary, std::ios::binary);
      sagmal::write_csrbin(out, base.form, "copy.csrbin");
    }
    for (const Weights weights : {Weights::none, Weights::file_or_seed}) {
      const Reading reading;
      const LoadedGraph from_mtx = reading.read(graph_file(name), weights);
      const LoadedGraph from_bin = reading.read(binary, weights);
      EXPECT_EQ(from_mtx.identity.hash, from_bin.identity.hash);
      const auto& a = from_mtx.graph.structure();
      const auto& b = from_bin.graph.structure();
      EXPECT_TRUE(std::equal(a.row_ptr().begin(), a.row_ptr().end(), b.row_ptr().begin(),
                             b.row_ptr().end()));
      EXPECT_TRUE(std::equal(a.col_idx().begin(), a.col_idx().end(), b.col_idx().begin(),
                             b.col_idx().end()));
      const auto wa = from_mtx.graph.weights();
      const auto wb = from_bin.graph.weights();
      EXPECT_TRUE(std::equal(wa.begin(), wa.end(), wb.begin(), wb.end()));
    }
  }
}

// Reads `file` and returns the message of the IoError or InputError.
std::string error_of(const std::filesystem::path& file) {
  const Reading reading;
  try {
    static_cast<void>(reading.read(file));
  } catch (const sagmal::Error& error) {
    return error.what();
  }
  return "no error";
}

TEST(GraphFiles, MissingFile) {
  const TempDir dir;
  EXPECT_EQ(error_of(dir.path() / "none.mtx"), "none.mtx: the file does not exist");
}

TEST(GraphFiles, FolderAsFile) {
  const TempDir dir;
  std::filesystem::create_directory(dir.path() / "folder.mtx");
  EXPECT_EQ(error_of(dir.path() / "folder.mtx"), "folder.mtx: the path is not a regular file");
}

TEST(GraphFiles, UnknownExtension) {
  const TempDir dir;
  const auto file = dir.write_file("graph.txt", "1 2\n");
  EXPECT_EQ(error_of(file), "graph.txt: unknown graph file type '.txt'; use .mtx or .csrbin");
}

TEST(GraphFiles, CompressedFile) {
  const TempDir dir;
  const auto file = dir.write_file("graph.mtx.gz", "not a gzip file");
  EXPECT_EQ(error_of(file),
            "graph.mtx.gz: compressed files are not supported; unpack the file first");
}

TEST(GraphFiles, UnreadableFile) {
  const TempDir dir;
  std::ifstream source(graph_file("triangle.mtx"), std::ios::binary);
  const std::string content((std::istreambuf_iterator<char>(source)),
                            std::istreambuf_iterator<char>());
  const auto file = dir.write_file("locked.mtx", content);
  std::filesystem::permissions(file, std::filesystem::perms::none);
  if (std::ifstream(file).is_open()) {
    std::filesystem::permissions(file, std::filesystem::perms::owner_all);
    GTEST_SKIP() << "the user can read a file without permissions (root)";
  }
  EXPECT_EQ(error_of(file), "locked.mtx: cannot open the file");
  std::filesystem::permissions(file, std::filesystem::perms::owner_all);
}

TEST(GraphFiles, NoFolderInMessages) {
  const TempDir dir;
  std::filesystem::create_directory(dir.path() / "folder.mtx");
  const std::vector<std::filesystem::path> files{
      dir.path() / "none.mtx", dir.path() / "folder.mtx", dir.write_file("g.txt", ""),
      dir.write_file("g.mtx.xz", ""), dir.write_file("broken.mtx", "%%MatrixMarket\n")};
  const std::string folder = dir.path().string();
  for (const auto& file : files) {
    const std::string message = error_of(file);
    SCOPED_TRACE(message);
    EXPECT_NE(message, "no error");
    EXPECT_EQ(message.find(folder), std::string::npos);
    EXPECT_EQ(message.rfind(file.filename().string(), 0), 0U);
  }
}

}  // namespace
