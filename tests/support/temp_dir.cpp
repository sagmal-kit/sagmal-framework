#include "support/temp_dir.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace sagmal::testing {

namespace {

// The name of the current test with only the characters [A-Za-z0-9_-].
std::string test_name() {
  const ::testing::TestInfo* const info = ::testing::UnitTest::GetInstance()->current_test_info();
  std::string name = info == nullptr ? std::string("no-test")
                                     : std::string(info->test_suite_name()) + "-" + info->name();
  for (char& c : name) {
    const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                      c == '_' || c == '-';
    if (!keep) {
      c = '_';
    }
  }
  return name;
}

}  // namespace

TempDir::TempDir() {
  const std::filesystem::path base = std::filesystem::temp_directory_path();
  const std::string stem = "sagmal-" + test_name() + "-" + std::to_string(::getpid());
  for (int attempt = 0; attempt < 1000; ++attempt) {
    std::filesystem::path candidate = base / (stem + "-" + std::to_string(attempt));
    std::error_code error;
    if (std::filesystem::create_directory(candidate, error)) {
      path_ = std::move(candidate);
      return;
    }
  }
  throw std::runtime_error("TempDir: cannot make a temporary folder");
}

TempDir::~TempDir() {
  std::error_code error;
  std::filesystem::remove_all(path_, error);
}

std::filesystem::path TempDir::write_file(std::string_view name, std::string_view content) const {
  std::filesystem::path file = path_ / std::filesystem::path(name);
  std::ofstream out(file, std::ios::out | std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.close();
  if (!out) {
    throw std::runtime_error("TempDir: cannot write the file " + std::string(name));
  }
  return file;
}

std::string TempDir::read_file(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::in | std::ios::binary);
  if (!in) {
    throw std::runtime_error("TempDir: cannot read the file " + file.filename().string());
  }
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace sagmal::testing
