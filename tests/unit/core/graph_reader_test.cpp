// Unit tests of the graph reader (docs/architecture.md, 12.8).

#include "sagmal/core/internal/graph_reader.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "sagmal/core/internal/csrbin.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/weights.hpp"
#include "support/memory_opener.hpp"

namespace {

using sagmal::Direction;
using sagmal::GraphRequest;
using sagmal::LoadedGraph;
using sagmal::StandardGraphReader;
using sagmal::Weights;
using sagmal::testing::MemoryOpener;

constexpr const char* triangle_mtx =
    "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 3\n2 1\n3 1\n3 2\n";

// One self-loop, an arc two times, an arc without its reverse, and an edge
// with different weights in the two directions. The weights are integers from
// 1 to 1024 (ADR-005, point 5).
constexpr const char* messy_mtx =
    "%%MatrixMarket matrix coordinate real general\n4 4 6\n2 2 1.0\n1 2 2.0\n1 2 5.0\n"
    "3 4 1.0\n4 1 2\n1 4 3\n";

// A directed cycle 1 -> 2 -> 3 -> 1 without values.
constexpr const char* directed_mtx =
    "%%MatrixMarket matrix coordinate pattern general\n3 3 3\n1 2\n2 3\n3 1\n";

constexpr const char* zero_weight_mtx =
    "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 2 0\n2 1 1\n";

struct Fixture {
  MemoryOpener opener;
  std::ostringstream err;
  sagmal::Log log{err};
  StandardGraphReader reader{opener, log};

  LoadedGraph read(const sagmal::GraphSource& source, Direction direction = Direction::undirected,
                   Weights weights = Weights::none, std::uint64_t seed = 1) const {
    return reader.read(GraphRequest{source, direction, weights, seed});
  }
};

std::string csrbin_of(const std::string& mtx) {
  std::istringstream in(mtx);
  const sagmal::NormalizeResult result =
      sagmal::normalize(sagmal::read_matrix_market(in, "x.mtx", sagmal::ValueCheck::finite));
  std::ostringstream out;
  sagmal::write_csrbin(out, result.form, "x.csrbin");
  return out.str();
}

TEST(Reader, DispatchesOnExtension) {
  Fixture f;
  f.opener.add_file("data/tri.mtx", triangle_mtx);
  f.opener.add_file("data/tri.csrbin", csrbin_of(triangle_mtx));
  const LoadedGraph mtx = f.read(std::filesystem::path("data/tri.mtx"));
  const LoadedGraph bin = f.read(std::filesystem::path("data/tri.csrbin"));
  EXPECT_EQ(mtx.graph.vertices(), 3);
  EXPECT_EQ(mtx.graph.entries(), 6);
  EXPECT_EQ(bin.graph.entries(), 6);
  EXPECT_EQ(mtx.identity.hash, 0x1ffd722f18ffb733ULL);
  EXPECT_EQ(bin.identity.hash, mtx.identity.hash);
  EXPECT_EQ(f.opener.open_calls(), 2);
}

TEST(Reader, UnknownAndCompressedExtension) {
  Fixture f;
  f.opener.add_file("data/tri.txt", triangle_mtx);
  f.opener.add_file("data/tri.mtx.gz", triangle_mtx);
  try {
    static_cast<void>(f.read(std::filesystem::path("data/tri.txt")));
    FAIL() << "no InputError";
  } catch (const sagmal::InputError& error) {
    EXPECT_STREQ(error.what(), "tri.txt: unknown graph file type '.txt'; use .mtx or .csrbin");
  }
  try {
    static_cast<void>(f.read(std::filesystem::path("data/tri.mtx.gz")));
    FAIL() << "no InputError";
  } catch (const sagmal::InputError& error) {
    EXPECT_STREQ(error.what(),
                 "tri.mtx.gz: compressed files are not supported; unpack the file first");
  }
  EXPECT_EQ(f.opener.open_calls(), 0);
}

TEST(Reader, GeneratorSource) {
  const Fixture f;
  const LoadedGraph loaded = f.read(sagmal::parse_generator_spec("cycle:n=5"));
  EXPECT_EQ(loaded.graph.vertices(), 5);
  EXPECT_EQ(loaded.graph.entries(), 10);
  EXPECT_TRUE(loaded.graph.symmetric());
  EXPECT_EQ(f.opener.open_calls(), 0);
}

TEST(Reader, IdentityOfFileAndGenerator) {
  Fixture f;
  f.opener.add_file("deep/folder/tri.mtx", triangle_mtx);
  const LoadedGraph file = f.read(std::filesystem::path("deep/folder/tri.mtx"));
  EXPECT_EQ(file.identity.name, "tri.mtx");
  EXPECT_EQ(file.identity.source, sagmal::SourceKind::file);
  EXPECT_EQ(file.identity.params, "");
  const auto spec = sagmal::parse_generator_spec("path:n=4");
  const LoadedGraph generated = f.read(spec);
  EXPECT_EQ(generated.identity.name, "path");
  EXPECT_EQ(generated.identity.source, sagmal::SourceKind::generator);
  EXPECT_EQ(generated.identity.params, sagmal::canonical_params(spec));
  EXPECT_EQ(generated.identity.params, "n=4,permute=0");
}

TEST(Reader, WarnLineForEachCorrection) {
  Fixture f;
  f.opener.add_file("messy.mtx", messy_mtx);
  const LoadedGraph loaded =
      f.read(std::filesystem::path("messy.mtx"), Direction::undirected, Weights::file_or_seed);
  const std::vector<std::string> expected{
      "graph 'messy.mtx': 1 self-loops removed",
      "graph 'messy.mtx': 1 multiple arcs merged; each keeps the largest weight",
      "graph 'messy.mtx': graph made symmetric; 2 arcs added",
      "graph 'messy.mtx': 1 edges had different weights in the two directions; both arcs got "
      "the larger weight"};
  EXPECT_EQ(f.log.warnings(), expected);
  EXPECT_EQ(loaded.corrections.self_loops, 1);
  EXPECT_EQ(loaded.corrections.merged, 1);
  EXPECT_EQ(loaded.corrections.added, 2);
  EXPECT_EQ(loaded.corrections.unequal, 1);
  EXPECT_TRUE(loaded.graph.symmetric());
  EXPECT_NE(f.err.str().find("[WARN] graph 'messy.mtx': 1 self-loops removed"), std::string::npos);
}

TEST(Reader, MergedLineForPatternHasNoWeightClause) {
  Fixture f;
  f.opener.add_file("dup.mtx",
                    "%%MatrixMarket matrix coordinate pattern general\n2 2 3\n1 2\n1 2\n2 1\n");
  static_cast<void>(f.read(std::filesystem::path("dup.mtx")));
  EXPECT_EQ(f.log.warnings(), std::vector<std::string>{"graph 'dup.mtx': 1 multiple arcs merged"});
}

TEST(Reader, NoWarnWithoutCorrection) {
  Fixture f;
  f.opener.add_file("tri.mtx", triangle_mtx);
  static_cast<void>(f.read(std::filesystem::path("tri.mtx")));
  EXPECT_TRUE(f.log.warnings().empty());
  EXPECT_EQ(f.err.str(), "");
}

TEST(Reader, GeneratorWarnsOnlySymmetry) {
  const Fixture f;
  const LoadedGraph loaded = f.read(sagmal::parse_generator_spec("gnm-directed:n=20,m=60"));
  ASSERT_GT(loaded.corrections.added, 0);
  const std::vector<std::string> expected{"graph 'gnm-directed': graph made symmetric; " +
                                          std::to_string(loaded.corrections.added) + " arcs added"};
  EXPECT_EQ(f.log.warnings(), expected);
}

TEST(Reader, SymmetricFileGivesNoAddedLine) {
  Fixture f;
  f.opener.add_file("tri.mtx", triangle_mtx);
  const LoadedGraph loaded = f.read(std::filesystem::path("tri.mtx"));
  EXPECT_EQ(loaded.corrections.added, 0);
  EXPECT_TRUE(f.log.warnings().empty());
}

TEST(Reader, WeightsNoneDropsValues) {
  Fixture f;
  f.opener.add_file("messy.mtx", messy_mtx);
  const LoadedGraph loaded = f.read(std::filesystem::path("messy.mtx"));
  EXPECT_FALSE(loaded.graph.has_weights());
  EXPECT_FALSE(loaded.weights_from_seed);
}

TEST(Reader, FileOrSeedKeepsFileValues) {
  Fixture f;
  f.opener.add_file("messy.mtx", messy_mtx);
  const LoadedGraph loaded =
      f.read(std::filesystem::path("messy.mtx"), Direction::as_stored, Weights::file_or_seed);
  EXPECT_FALSE(loaded.weights_from_seed);
  ASSERT_TRUE(loaded.graph.has_weights());
  // Row 0 holds the arcs (0,1) with the merged weight 5 and (0,3) with 3.
  const auto weights = loaded.graph.weights();
  ASSERT_GE(weights.size(), 2U);
  EXPECT_EQ(weights[0], 5.0);
  EXPECT_EQ(weights[1], 3.0);
}

TEST(Reader, FileOrSeedMakesSeedWeights) {
  Fixture f;
  f.opener.add_file("tri.mtx", triangle_mtx);
  const LoadedGraph loaded =
      f.read(std::filesystem::path("tri.mtx"), Direction::undirected, Weights::file_or_seed, 9);
  EXPECT_TRUE(loaded.weights_from_seed);
  const auto weights = loaded.graph.weights();
  const auto expected = sagmal::seed_weights(loaded.graph.structure(), 9);
  EXPECT_TRUE(std::equal(weights.begin(), weights.end(), expected.begin(), expected.end()));
  EXPECT_TRUE(loaded.graph.symmetric());
}

TEST(Reader, FileOrSeedRefusesZeroWithLine) {
  Fixture f;
  f.opener.add_file("zero.mtx", zero_weight_mtx);
  try {
    static_cast<void>(
        f.read(std::filesystem::path("zero.mtx"), Direction::undirected, Weights::file_or_seed));
    FAIL() << "no InputError";
  } catch (const sagmal::InputError& error) {
    EXPECT_EQ(error.kind(), sagmal::PositionKind::line);
    EXPECT_EQ(error.position(), 3U);
    EXPECT_NE(std::string(error.what()).find("zero.mtx:3: "), std::string::npos);
  }
}

TEST(Reader, NoneAcceptsZeroWeight) {
  Fixture f;
  f.opener.add_file("zero.mtx", zero_weight_mtx);
  const LoadedGraph loaded = f.read(std::filesystem::path("zero.mtx"));
  EXPECT_EQ(loaded.graph.entries(), 2);
  EXPECT_FALSE(loaded.graph.has_weights());
}

TEST(Reader, AsStoredKeepsDirected) {
  Fixture f;
  f.opener.add_file("cycle.mtx", directed_mtx);
  const LoadedGraph loaded = f.read(std::filesystem::path("cycle.mtx"), Direction::as_stored);
  EXPECT_EQ(loaded.graph.entries(), 3);
  EXPECT_FALSE(loaded.graph.symmetric());
  EXPECT_TRUE(f.log.warnings().empty());
}

TEST(Reader, UndirectedSymmetrizesBinary) {
  Fixture f;
  f.opener.add_file("cycle.csrbin", csrbin_of(directed_mtx));
  const LoadedGraph loaded = f.read(std::filesystem::path("cycle.csrbin"));
  EXPECT_EQ(loaded.graph.entries(), 6);
  EXPECT_TRUE(loaded.graph.symmetric());
  EXPECT_EQ(loaded.corrections.added, 3);
  EXPECT_EQ(f.log.warnings(),
            std::vector<std::string>{"graph 'cycle.csrbin': graph made symmetric; 3 arcs added"});
}

TEST(Reader, HashIndependentOfRequest) {
  Fixture f;
  f.opener.add_file("messy.mtx", messy_mtx);
  const std::filesystem::path file("messy.mtx");
  std::set<std::uint64_t> hashes;
  for (const Direction direction : {Direction::as_stored, Direction::undirected}) {
    for (const Weights weights : {Weights::none, Weights::file_or_seed}) {
      hashes.insert(f.read(file, direction, weights).identity.hash);
    }
  }
  EXPECT_EQ(hashes.size(), 1U);
}

TEST(Reader, MissingFileIsIoError) {
  const Fixture f;
  try {
    static_cast<void>(f.read(std::filesystem::path("some/folder/none.mtx")));
    FAIL() << "no IoError";
  } catch (const sagmal::IoError& error) {
    const std::string text = error.what();
    EXPECT_EQ(text.rfind("none.mtx: ", 0), 0U);
    EXPECT_EQ(text.find("some/folder"), std::string::npos);
  }
}

}  // namespace
