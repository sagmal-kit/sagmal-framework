// A temporary folder for one test. The name comes from the test name and the
// process id. The destructor removes the folder (RAII).

#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace sagmal::testing {

class TempDir {
 public:
  // Makes a new, empty folder under std::filesystem::temp_directory_path().
  TempDir();
  ~TempDir();
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  TempDir(TempDir&&) = delete;
  TempDir& operator=(TempDir&&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  // Writes the file `name` in binary mode and returns its path.
  [[nodiscard]] std::filesystem::path write_file(std::string_view name,
                                                 std::string_view content) const;
  // The content of a file, in binary mode.
  [[nodiscard]] static std::string read_file(const std::filesystem::path& file);

 private:
  std::filesystem::path path_;
};

}  // namespace sagmal::testing
