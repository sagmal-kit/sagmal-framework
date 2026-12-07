#include "sagmal/core/internal/input.hpp"

#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <memory>
#include <string>
#include <system_error>

#include "sagmal/core/internal/errors.hpp"

namespace sagmal {

namespace {

namespace fs = std::filesystem;

// The type of the file. Not found is a normal answer; another error of the
// file system gives IoError.
fs::file_type file_type_of(const fs::path& file) {
  std::error_code error;
  const fs::file_status status = fs::status(file, error);
  if (status.type() == fs::file_type::not_found) {
    return fs::file_type::not_found;
  }
  if (error) {
    throw IoError(display_name(file), "cannot check the file");
  }
  return status.type();
}

}  // namespace

std::unique_ptr<std::istream> FileSystemOpener::open(const std::filesystem::path& file) const {
  const fs::file_type type = file_type_of(file);
  if (type == fs::file_type::not_found) {
    throw IoError(display_name(file), "the file does not exist");
  }
  if (type != fs::file_type::regular) {
    throw IoError(display_name(file), "the path is not a regular file");
  }
  auto stream = std::make_unique<std::ifstream>(file, std::ios::in | std::ios::binary);
  if (!stream->is_open()) {
    throw IoError(display_name(file), "cannot open the file");
  }
  return stream;
}

bool FileSystemOpener::exists(const std::filesystem::path& file) const {
  return file_type_of(file) != fs::file_type::not_found;
}

bool FileSystemOpener::is_folder(const std::filesystem::path& folder) const {
  return file_type_of(folder) == fs::file_type::directory;
}

std::string display_name(const std::filesystem::path& file) {
  std::string name = file.filename().string();
  if (name.empty()) {
    name = file.parent_path().filename().string();
  }
  return name;
}

}  // namespace sagmal
