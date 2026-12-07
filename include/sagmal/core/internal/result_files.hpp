// The adapter of the full-result files (docs/architecture.md, 13.23;
// section 3, rules 4 and 5). Tests give a fake.

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <ostream>

namespace sagmal {

class ResultFiles {
 public:
  virtual ~ResultFiles() = default;
  // The free bytes of the file system of the folder.
  // IoError(display_name(folder), reason) on failure.
  [[nodiscard]] virtual std::uintmax_t free_bytes(const std::filesystem::path& folder) const = 0;
  // Opens <file>.part for writing. IoError(display_name(file), reason) on
  // failure. The caller flushes the stream, checks it and destroys it before
  // commit.
  [[nodiscard]] virtual std::unique_ptr<std::ostream> create_part(
      const std::filesystem::path& file) = 0;
  // Renames <file>.part to <file>. IoError(display_name(file), reason) on
  // failure.
  virtual void commit(const std::filesystem::path& file) = 0;
  // Removes <file>.part, if it exists.
  virtual void discard(const std::filesystem::path& file) noexcept = 0;
};

// The real file system: std::filesystem::space, std::ofstream, rename.
class FileSystemResultFiles final : public ResultFiles {
 public:
  [[nodiscard]] std::uintmax_t free_bytes(const std::filesystem::path& folder) const override;
  [[nodiscard]] std::unique_ptr<std::ostream> create_part(
      const std::filesystem::path& file) override;
  void commit(const std::filesystem::path& file) override;
  void discard(const std::filesystem::path& file) noexcept override;
};

// "<file>.part".
[[nodiscard]] std::filesystem::path part_file_of(const std::filesystem::path& file);

// Writes <file> through <file>.part (13.23; rules/layer-2/cli.md):
// create_part, body, flush, a check of the stream, commit. An exception
// calls discard and leaves the function. A failed stream gives
// IoError(display_name(file), "cannot write the file").
void write_through_part(ResultFiles& files, const std::filesystem::path& file,
                        const std::function<void(std::ostream&)>& body);

}  // namespace sagmal
