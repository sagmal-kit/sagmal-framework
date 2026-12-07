// Tests of the .csrbin reader and writer with real files
// (docs/architecture.md, 12.1).

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/csrbin.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"
#include "support/csr_compare.hpp"
#include "support/temp_dir.hpp"

namespace sagmal {
namespace {

NormalForm weighted_form() {
  return NormalForm{CsrMatrix<pattern_t>(3, 3, {0, 2, 3, 5}, {1, 2, 2, 0, 1}),
                    {1.5, 2.5, 3.0, 4.0, 5.0}};
}

std::filesystem::path write_file(const testing::TempDir& dir, const std::string& name,
                                 const NormalForm& form) {
  const std::filesystem::path file = dir.path() / name;
  std::ofstream out(file, std::ios_base::binary | std::ios_base::trunc);
  write_csrbin(out, form, name);
  return file;
}

CsrbinContent read_file(const std::filesystem::path& file) {
  const FileSystemOpener opener;
  const std::unique_ptr<std::istream> in = opener.open(file);
  return read_csrbin(*in, display_name(file), ValueCheck::finite);
}

// Reads the file and returns the error text. The text must not name the
// folder.
std::string error_of(const testing::TempDir& dir, const std::filesystem::path& file) {
  try {
    static_cast<void>(read_file(file));
  } catch (const InputError& error) {
    const std::string message = error.what();
    EXPECT_EQ(message.find(dir.path().string()), std::string::npos) << message;
    return message;
  }
  return "no error";
}

TEST(CsrbinFiles, RoundTripThroughFile) {
  const testing::TempDir dir;
  const NormalForm form = weighted_form();
  const std::filesystem::path file = write_file(dir, "graph.csrbin", form);
  EXPECT_EQ(std::filesystem::file_size(file), 156U);
  const CsrbinContent content = read_file(file);
  EXPECT_TRUE(testing::same_form(content.form, form));
  EXPECT_FALSE(content.symmetric);
  EXPECT_EQ(content.hash, graph_hash(form.structure, form.values));
}

TEST(CsrbinFiles, TruncatedCopyOnDisk) {
  const testing::TempDir dir;
  const std::string bytes =
      testing::TempDir::read_file(write_file(dir, "a.csrbin", weighted_form()));
  const auto file = dir.write_file("short.csrbin", bytes.substr(0, bytes.size() - 8));
  EXPECT_EQ(error_of(dir, file),
            "short.csrbin: the header gives 156 bytes; the file has 148 bytes");
  const auto header = dir.write_file("header.csrbin", bytes.substr(0, 40));
  EXPECT_EQ(error_of(dir, header), "header.csrbin: the file has 40 bytes; the header needs 64");
}

TEST(CsrbinFiles, ExtendedCopyOnDisk) {
  const testing::TempDir dir;
  const std::string bytes =
      testing::TempDir::read_file(write_file(dir, "a.csrbin", weighted_form()));
  const auto file = dir.write_file("long.csrbin", bytes + "x");
  EXPECT_EQ(error_of(dir, file), "long.csrbin: the header gives 156 bytes; the file has 157 bytes");
}

TEST(CsrbinFiles, BitFlippedCopyOnDisk) {
  const testing::TempDir dir;
  std::string bytes = testing::TempDir::read_file(write_file(dir, "a.csrbin", weighted_form()));
  bytes[120] = static_cast<char>(bytes[120] ^ 0x10);  // a bit of the first value
  const auto file = dir.write_file("flipped.csrbin", bytes);
  EXPECT_EQ(error_of(dir, file),
            "flipped.csrbin: byte 48: the graph hash in the header differs from the content; the "
            "file is damaged");
}

}  // namespace
}  // namespace sagmal
