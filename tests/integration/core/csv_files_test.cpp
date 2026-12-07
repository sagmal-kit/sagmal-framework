// Integration tests of the CSV file writer on real files (docs/architecture.md, 12.5).

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "support/temp_dir.hpp"

namespace {

using sagmal::CsvField;
using sagmal::CsvFileWriter;
using sagmal::testing::TempDir;

std::vector<std::string> columns() { return {"part", "calls"}; }

std::vector<CsvField> row(const char* part, std::int64_t calls) {
  return {std::string(part), calls};
}

TEST(CsvFiles, NewFileGetsHeader) {
  const TempDir dir;
  const auto file = dir.path() / "results.csv";
  {
    CsvFileWriter writer(file, columns());
    writer.write_row(row("spmv", 1));
  }
  EXPECT_EQ(TempDir::read_file(file), "part,calls\r\nspmv,1\r\n");
}

TEST(CsvFiles, EmptyFileGetsHeader) {
  const TempDir dir;
  const auto file = dir.write_file("results.csv", "");
  {
    CsvFileWriter writer(file, columns());
    writer.write_row(row("spmv", 2));
  }
  EXPECT_EQ(TempDir::read_file(file), "part,calls\r\nspmv,2\r\n");
}

TEST(CsvFiles, AppendSameHeaderTwoWriters) {
  const TempDir dir;
  const auto file = dir.path() / "results.csv";
  {
    CsvFileWriter writer(file, columns());
    writer.write_row(row("a", 1));
  }
  {
    CsvFileWriter writer(file, columns());
    writer.write_row(row("b", 2));
  }
  EXPECT_EQ(TempDir::read_file(file), "part,calls\r\na,1\r\nb,2\r\n");
}

TEST(CsvFiles, OtherHeaderRefusedFileUnchanged) {
  const TempDir dir;
  const std::string content = "part,time_s\r\na,1\r\n";
  const auto file = dir.write_file("results.csv", content);
  try {
    const CsvFileWriter writer(file, columns());
    FAIL() << "no InputError";
  } catch (const sagmal::InputError& error) {
    EXPECT_EQ(error.kind(), sagmal::PositionKind::line);
    EXPECT_EQ(error.position(), 1U);
    EXPECT_STREQ(error.what(),
                 "results.csv:1: the header differs from the columns of this run; use another "
                 "file");
  }
  EXPECT_EQ(TempDir::read_file(file), content);
}

TEST(CsvFiles, IncompleteLastRowRefused) {
  const TempDir dir;
  const std::string content = "part,calls\r\na,1";
  const auto file = dir.write_file("results.csv", content);
  try {
    const CsvFileWriter writer(file, columns());
    FAIL() << "no InputError";
  } catch (const sagmal::InputError& error) {
    EXPECT_STREQ(error.what(),
                 "results.csv: the last row is not complete; repair or remove the file");
  }
  EXPECT_EQ(TempDir::read_file(file), content);
}

TEST(CsvFiles, MissingFolderIsIoError) {
  const TempDir dir;
  try {
    const CsvFileWriter writer(dir.path() / "missing" / "results.csv", columns());
    FAIL() << "no IoError";
  } catch (const sagmal::IoError& error) {
    const std::string text = error.what();
    EXPECT_EQ(text, "results.csv: cannot open the file");
    EXPECT_EQ(text.find(dir.path().string()), std::string::npos);
  }
}

TEST(CsvFiles, FolderIsIoError) {
  const TempDir dir;
  std::filesystem::create_directory(dir.path() / "results.csv");
  EXPECT_THROW(CsvFileWriter(dir.path() / "results.csv", columns()), sagmal::IoError);
}

// A named pipe is not a regular file. The writer must not read from it, or the
// constructor blocks for ever (for example with --csv /dev/stdout | cat).
TEST(CsvFiles, NamedPipeGetsHeaderWithoutCheck) {
  const TempDir dir;
  const auto pipe = dir.path() / "results.csv";
  ASSERT_EQ(::mkfifo(pipe.c_str(), S_IRUSR | S_IWUSR), 0);
  std::string received;
  std::thread reader([&pipe, &received] {
    const std::ifstream in(pipe, std::ios::binary);
    std::ostringstream all;
    all << in.rdbuf();
    received = all.str();
  });
  try {
    CsvFileWriter writer(pipe, columns());
    writer.write_row(row("spmv", 1));
  } catch (const std::exception& error) {
    // Open the pipe once for writing, so that the reader thread can end.
    const std::ofstream release(pipe, std::ios::binary);
    reader.join();
    FAIL() << error.what();
  }
  reader.join();
  EXPECT_EQ(received, "part,calls\r\nspmv,1\r\n");
}

TEST(CsvFiles, EachRowOnDiskAfterWrite) {
  const TempDir dir;
  const auto file = dir.path() / "results.csv";
  CsvFileWriter writer(file, columns());
  EXPECT_EQ(TempDir::read_file(file), "part,calls\r\n");
  writer.write_row(row("a", 1));
  EXPECT_EQ(TempDir::read_file(file), "part,calls\r\na,1\r\n");
  writer.write_row(row("b", 2));
  EXPECT_EQ(TempDir::read_file(file), "part,calls\r\na,1\r\nb,2\r\n");
}

}  // namespace
