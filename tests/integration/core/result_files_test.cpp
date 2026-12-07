// Tests of FileSystemResultFiles with real files in a temporary folder
// (docs/architecture.md, 13.23).

#include "sagmal/core/internal/result_files.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <ostream>
#include <string>

#include "sagmal/core/internal/errors.hpp"
#include "support/temp_dir.hpp"

namespace sagmal {
namespace {

TEST(ResultFiles, PartThenCommit) {
  const testing::TempDir dir;
  FileSystemResultFiles files;
  const auto file = dir.path() / "r.txt";
  EXPECT_EQ(part_file_of(file), dir.path() / "r.txt.part");
  {
    const auto out = files.create_part(file);
    *out << "abc\n";
    out->flush();
    ASSERT_TRUE(static_cast<bool>(*out));
  }
  EXPECT_TRUE(std::filesystem::exists(dir.path() / "r.txt.part"));
  EXPECT_FALSE(std::filesystem::exists(file));
  files.commit(file);
  EXPECT_FALSE(std::filesystem::exists(dir.path() / "r.txt.part"));
  EXPECT_EQ(testing::TempDir::read_file(file), "abc\n");
}

TEST(ResultFiles, CreateTruncatesAnOldPart) {
  const testing::TempDir dir;
  FileSystemResultFiles files;
  static_cast<void>(dir.write_file("r.txt.part", "old content"));
  {
    const auto out = files.create_part(dir.path() / "r.txt");
    *out << "new";
  }
  EXPECT_EQ(testing::TempDir::read_file(dir.path() / "r.txt.part"), "new");
}

TEST(ResultFiles, DiscardRemovesPart) {
  const testing::TempDir dir;
  FileSystemResultFiles files;
  const auto file = dir.path() / "r.txt";
  { const auto out = files.create_part(file); }
  files.discard(file);
  EXPECT_FALSE(std::filesystem::exists(part_file_of(file)));
  files.discard(file);  // no part file: nothing happens
}

TEST(ResultFiles, FreeBytes) {
  const testing::TempDir dir;
  const FileSystemResultFiles files;
  EXPECT_GT(files.free_bytes(dir.path()), 0U);
}

TEST(ResultFiles, ErrorsNameTheFileWithoutFolder) {
  const testing::TempDir dir;
  FileSystemResultFiles files;
  const auto missing = dir.path() / "no-folder" / "r.txt";
  try {
    static_cast<void>(files.create_part(missing));
    FAIL() << "no IoError";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "r.txt: cannot open the file");
  }
  try {
    files.commit(dir.path() / "never.txt");
    FAIL() << "no IoError";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "never.txt: cannot rename the file");
  }
  try {
    static_cast<void>(files.free_bytes(dir.path() / "absent-folder"));
    FAIL() << "no IoError";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "absent-folder: cannot read the free space of the folder");
  }
}

}  // namespace
}  // namespace sagmal
