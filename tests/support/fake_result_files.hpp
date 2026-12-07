// A fake of the adapter ResultFiles (docs/architecture.md, 13.23): it keeps
// the text of each file in memory, keyed by the file name without its
// folder, and can refuse each step.

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "sagmal/core/internal/result_files.hpp"

namespace sagmal::testing {

class FakeResultFiles final : public ResultFiles {
 public:
  [[nodiscard]] std::uintmax_t free_bytes(const std::filesystem::path& folder) const override;
  [[nodiscard]] std::unique_ptr<std::ostream> create_part(
      const std::filesystem::path& file) override;
  void commit(const std::filesystem::path& file) override;
  void discard(const std::filesystem::path& file) noexcept override;

  std::uintmax_t free = std::uintmax_t{1} << 30U;
  bool fail_free = false;                    // free_bytes throws IoError
  bool fail_create = false;                  // create_part throws IoError
  bool fail_stream = false;                  // the stream of create_part fails at its first write
  bool fail_commit = false;                  // commit throws IoError
  std::map<std::string, std::string> parts;  // <name>: the text of <name>.part
  std::map<std::string, std::string> files;  // <name>: the text after commit
  std::vector<std::string> committed, discarded;
};

}  // namespace sagmal::testing
