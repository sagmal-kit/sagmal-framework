// Tests of display_name, graph_format_of, suite_group (docs/architecture.md,
// 15.3.5) and the fake MemoryOpener.

#include "sagmal/core/internal/input.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <istream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <system_error>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "support/memory_opener.hpp"
#include "support/temp_dir.hpp"

namespace sagmal {
namespace {

std::string error_of_format(const std::filesystem::path& file) {
  try {
    static_cast<void>(graph_format_of(file));
  } catch (const InputError& error) {
    EXPECT_EQ(error.kind(), PositionKind::none);
    return error.what();
  }
  return "no error";
}

TEST(DisplayName, FileNameWithoutFolder) {
  EXPECT_EQ(display_name("graph.mtx"), "graph.mtx");
  EXPECT_EQ(display_name("data/suite/graph.mtx"), "graph.mtx");
  EXPECT_EQ(display_name("/home/user/data/graph.csrbin"), "graph.csrbin");
}

TEST(DisplayName, TrailingSlash) {
  EXPECT_EQ(display_name("data/suite/"), "suite");
  EXPECT_EQ(display_name("suite/"), "suite");
}

TEST(GraphFormatOf, MtxAndCsrbin) {
  EXPECT_EQ(graph_format_of("a/b.mtx"), GraphFormat::matrix_market);
  EXPECT_EQ(graph_format_of("b.csrbin"), GraphFormat::csrbin);
  EXPECT_EQ(graph_format_of("x.y.mtx"), GraphFormat::matrix_market);
}

TEST(GraphFormatOf, CompressedAndUnknownMessages) {
  for (const std::string extension : {".gz", ".bz2", ".xz", ".zip"}) {
    EXPECT_EQ(error_of_format("/data/g.mtx" + extension),
              "g.mtx" + extension + ": compressed files are not supported; unpack the file first");
  }
  EXPECT_EQ(error_of_format("/data/g.txt"),
            "g.txt: unknown graph file type '.txt'; use .mtx or .csrbin");
  EXPECT_EQ(error_of_format("/data/graph"),
            "graph: unknown graph file type ''; use .mtx or .csrbin");
}

TEST(GraphFormatOf, CaseSensitive) {
  EXPECT_EQ(error_of_format("g.MTX"), "g.MTX: unknown graph file type '.MTX'; use .mtx or .csrbin");
  EXPECT_EQ(error_of_format("g.Csrbin"),
            "g.Csrbin: unknown graph file type '.Csrbin'; use .mtx or .csrbin");
}

TEST(SourceKindName, Names) {
  EXPECT_EQ(source_kind_name(SourceKind::file), "file");
  EXPECT_EQ(source_kind_name(SourceKind::generator), "generator");
}

std::string io_error_of(const InputOpener& opener, const std::filesystem::path& file) {
  try {
    static_cast<void>(opener.open(file));
  } catch (const IoError& error) {
    return error.what();
  }
  return "no error";
}

TEST(MemoryOpener, FakeBehaves) {
  testing::MemoryOpener opener;
  opener.add_file("dir/a.mtx", "content\r\n");
  opener.add_folder("dir/sub.mtx");
  opener.add_broken("dir/broken.mtx");
  EXPECT_TRUE(opener.exists("dir/a.mtx"));
  EXPECT_TRUE(opener.exists("dir/./a.mtx"));
  EXPECT_TRUE(opener.exists("dir/sub.mtx"));
  EXPECT_FALSE(opener.exists("dir/b.mtx"));
  const std::unique_ptr<std::istream> in = opener.open("dir/a.mtx");
  const std::string content{std::istreambuf_iterator<char>(*in), std::istreambuf_iterator<char>()};
  EXPECT_EQ(content, "content\r\n");
  EXPECT_EQ(io_error_of(opener, "/x/dir/b.mtx"), "b.mtx: the file does not exist");
  EXPECT_EQ(io_error_of(opener, "dir/sub.mtx"), "sub.mtx: the path is not a regular file");
  EXPECT_EQ(io_error_of(opener, "dir/broken.mtx"), "broken.mtx: cannot check the file");
  EXPECT_THROW(static_cast<void>(opener.exists("dir/broken.mtx")), IoError);
  EXPECT_EQ(opener.open_calls(), 4);
}

// Sets the current folder of the process and restores the old one at the
// end of the scope.
class CurrentFolder {
 public:
  explicit CurrentFolder(const std::filesystem::path& folder)
      : old_(std::filesystem::current_path()) {
    std::filesystem::current_path(folder);
  }
  ~CurrentFolder() {
    std::error_code ignored;
    std::filesystem::current_path(old_, ignored);
  }
  CurrentFolder(const CurrentFolder&) = delete;
  CurrentFolder& operator=(const CurrentFolder&) = delete;
  CurrentFolder(CurrentFolder&&) = delete;
  CurrentFolder& operator=(CurrentFolder&&) = delete;

 private:
  std::filesystem::path old_;
};

std::optional<SuiteGroup> group_of(const std::filesystem::path& file) {
  return suite_group(GraphSource{file});
}

TEST(SuiteGroup, Names) {
  EXPECT_EQ(suite_group_name(SuiteGroup::medium), "medium");
  EXPECT_EQ(suite_group_name(SuiteGroup::large), "large");
}

TEST(SuiteGroup, LastFolderOfTheSuite) {
  EXPECT_EQ(group_of("/data/suite/medium/x.csrbin"), SuiteGroup::medium);
  EXPECT_EQ(group_of("/data/suite/large/x.csrbin"), SuiteGroup::large);
  EXPECT_EQ(group_of("/data/medium/large/x.csrbin"), SuiteGroup::large);
}

// The normal path counts: ".." and "." go away before the name is read.
TEST(SuiteGroup, NormalPath) {
  EXPECT_EQ(group_of("/data/suite/large/../medium/x.csrbin"), SuiteGroup::medium);
  EXPECT_EQ(group_of("/data/suite/medium/../large/./x.csrbin"), SuiteGroup::large);
  EXPECT_EQ(group_of("/data/suite/large/sub/../x.csrbin"), SuiteGroup::large);
}

TEST(SuiteGroup, RelativePath) {
  EXPECT_EQ(group_of("large/x.csrbin"), SuiteGroup::large);
  EXPECT_EQ(group_of("suite/medium/x.mtx"), SuiteGroup::medium);
}

// The repeat line of 13.11 shows only the file name: a student repeats the
// run from inside suite/large/, and the current folder gives the group.
TEST(SuiteGroup, BareFileNameInACurrentFolderNamedLarge) {
  const testing::TempDir tmp;
  const std::filesystem::path large = tmp.path() / "large";
  std::filesystem::create_directory(large);
  {
    const CurrentFolder inside(large);
    EXPECT_EQ(group_of("x.csrbin"), SuiteGroup::large);
    EXPECT_EQ(group_of("./x.csrbin"), SuiteGroup::large);
    EXPECT_EQ(group_of("../x.csrbin"), std::nullopt);
  }
  {
    const CurrentFolder inside(tmp.path());
    EXPECT_EQ(group_of("x.csrbin"), std::nullopt);
  }
}

// Exactly "medium" or "large": another folder, another case of the letters
// or a file without a folder give no group.
TEST(SuiteGroup, OtherFoldersHaveNoGroup) {
  EXPECT_EQ(group_of("/data/suite/x.csrbin"), std::nullopt);
  EXPECT_EQ(group_of("/data/Large/x.csrbin"), std::nullopt);
  EXPECT_EQ(group_of("Large/x.csrbin"), std::nullopt);
  EXPECT_EQ(group_of("/data/large-copy/x.csrbin"), std::nullopt);
  EXPECT_EQ(group_of("/data/large/sub/x.csrbin"), std::nullopt);
  EXPECT_EQ(group_of("/x.csrbin"), std::nullopt);
}

TEST(SuiteGroup, GeneratorHasNoGroup) {
  EXPECT_EQ(suite_group(GraphSource{GeneratorSpec{"path", {{"n", 10}}}}), std::nullopt);
  EXPECT_EQ(suite_group(GraphSource{GeneratorSpec{"large", {}}}), std::nullopt);
}

}  // namespace
}  // namespace sagmal
