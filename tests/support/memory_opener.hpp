// A fake of InputOpener that holds the files in memory (design-patterns.md,
// adapter for I/O). Unit tests use it instead of real files.

#pragma once

#include <filesystem>
#include <istream>
#include <map>
#include <memory>
#include <set>
#include <string>

#include "sagmal/core/internal/input.hpp"

namespace sagmal::testing {

class MemoryOpener final : public InputOpener {
 public:
  // Adds or replaces the file with this content.
  void add_file(const std::filesystem::path& file, std::string content);
  // The file exists, but it is a folder.
  void add_folder(const std::filesystem::path& file);
  // The check of the file gives an error of the file system.
  void add_broken(const std::filesystem::path& file);

  // IoError(display_name(file), reason) with the reasons of FileSystemOpener.
  [[nodiscard]] std::unique_ptr<std::istream> open(
      const std::filesystem::path& file) const override;
  [[nodiscard]] bool exists(const std::filesystem::path& file) const override;
  [[nodiscard]] bool is_folder(const std::filesystem::path& folder) const override;
  // The number of calls of open().
  [[nodiscard]] int open_calls() const noexcept { return open_calls_; }

 private:
  void check(const std::filesystem::path& file) const;

  std::map<std::string, std::string> files_;
  std::set<std::string> folders_;
  std::set<std::string> broken_;
  mutable int open_calls_ = 0;
};

}  // namespace sagmal::testing
