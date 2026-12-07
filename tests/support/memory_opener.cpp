#include "support/memory_opener.hpp"

#include <filesystem>
#include <ios>
#include <istream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"

namespace sagmal::testing {

namespace {

std::string key_of(const std::filesystem::path& file) { return file.lexically_normal().string(); }

}  // namespace

void MemoryOpener::add_file(const std::filesystem::path& file, std::string content) {
  files_[key_of(file)] = std::move(content);
}

void MemoryOpener::add_folder(const std::filesystem::path& file) { folders_.insert(key_of(file)); }

void MemoryOpener::add_broken(const std::filesystem::path& file) { broken_.insert(key_of(file)); }

void MemoryOpener::check(const std::filesystem::path& file) const {
  if (broken_.contains(key_of(file))) {
    throw IoError(display_name(file), "cannot check the file");
  }
}

std::unique_ptr<std::istream> MemoryOpener::open(const std::filesystem::path& file) const {
  ++open_calls_;
  check(file);
  const std::string key = key_of(file);
  if (folders_.contains(key)) {
    throw IoError(display_name(file), "the path is not a regular file");
  }
  const auto found = files_.find(key);
  if (found == files_.end()) {
    throw IoError(display_name(file), "the file does not exist");
  }
  return std::make_unique<std::istringstream>(found->second, std::ios::in | std::ios::binary);
}

bool MemoryOpener::exists(const std::filesystem::path& file) const {
  check(file);
  const std::string key = key_of(file);
  return files_.contains(key) || folders_.contains(key);
}

bool MemoryOpener::is_folder(const std::filesystem::path& folder) const {
  check(folder);
  return folders_.contains(key_of(folder));
}

}  // namespace sagmal::testing
