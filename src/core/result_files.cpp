// The full-result files on the real file system (docs/architecture.md,
// 13.23).

#include "sagmal/core/internal/result_files.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <memory>
#include <ostream>
#include <system_error>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"

namespace sagmal {

std::filesystem::path part_file_of(const std::filesystem::path& file) {
  std::filesystem::path part = file;
  part += ".part";
  return part;
}

std::uintmax_t FileSystemResultFiles::free_bytes(const std::filesystem::path& folder) const {
  std::error_code error;
  const std::filesystem::space_info space = std::filesystem::space(folder, error);
  if (error) {
    throw IoError(display_name(folder), "cannot read the free space of the folder");
  }
  return space.available;
}

std::unique_ptr<std::ostream> FileSystemResultFiles::create_part(
    const std::filesystem::path& file) {
  auto out =
      std::make_unique<std::ofstream>(part_file_of(file), std::ios::binary | std::ios::trunc);
  if (!out->is_open() || !*out) {
    throw IoError(display_name(file), "cannot open the file");
  }
  return out;
}

void FileSystemResultFiles::commit(const std::filesystem::path& file) {
  std::error_code error;
  std::filesystem::rename(part_file_of(file), file, error);
  if (error) {
    throw IoError(display_name(file), "cannot rename the file");
  }
}

void FileSystemResultFiles::discard(const std::filesystem::path& file) noexcept {
  std::error_code error;
  // Best effort: the caller already reports the failed write. A file that
  // stays has the name <file>.part, so it never looks complete
  // (rules/layer-2/cli.md).
  static_cast<void>(std::filesystem::remove(part_file_of(file), error));
}

void write_through_part(ResultFiles& files, const std::filesystem::path& file,
                        const std::function<void(std::ostream&)>& body) {
  try {
    {
      const std::unique_ptr<std::ostream> out = files.create_part(file);
      body(*out);
      out->flush();
      if (!*out) {
        throw IoError(display_name(file), "cannot write the file");
      }
    }
    files.commit(file);
  } catch (...) {
    files.discard(file);
    throw;
  }
}

}  // namespace sagmal
