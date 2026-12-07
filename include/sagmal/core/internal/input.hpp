// The adapter for file input (docs/architecture.md, section 3, rule 5).

#pragma once

#include <filesystem>
#include <istream>
#include <memory>
#include <string>

namespace sagmal {

// Opens input files. Tests give a fake that holds the files in memory.
class InputOpener {
 public:
  virtual ~InputOpener() = default;

  // Opens the file for reading in binary mode. Throws
  // IoError(display_name(file), reason).
  [[nodiscard]] virtual std::unique_ptr<std::istream> open(
      const std::filesystem::path& file) const = 0;
  // Throws IoError(display_name(file), "cannot check the file") if the file
  // system reports an error other than "not found".
  [[nodiscard]] virtual bool exists(const std::filesystem::path& file) const = 0;
  // True if the path is a folder. Throws IoError(display_name(folder),
  // "cannot check the file") as exists does.
  [[nodiscard]] virtual bool is_folder(const std::filesystem::path& folder) const = 0;
};

// The real file system: std::filesystem::status with an error code, and
// std::ifstream.
class FileSystemOpener final : public InputOpener {
 public:
  [[nodiscard]] std::unique_ptr<std::istream> open(
      const std::filesystem::path& file) const override;
  [[nodiscard]] bool exists(const std::filesystem::path& file) const override;
  [[nodiscard]] bool is_folder(const std::filesystem::path& folder) const override;
};

// The file name without the folder. A path with an empty file name (for
// example "data/") gives the last folder name.
[[nodiscard]] std::string display_name(const std::filesystem::path& file);

}  // namespace sagmal
