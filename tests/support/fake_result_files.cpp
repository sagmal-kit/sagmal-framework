#include "support/fake_result_files.hpp"

#include <cstdint>
#include <filesystem>
#include <ios>
#include <map>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>

#include "sagmal/core/internal/errors.hpp"

namespace sagmal::testing {

namespace {

// Writes its text into the map of the parts when the driver destroys it.
class PartStream final : public std::ostringstream {
 public:
  PartStream(std::map<std::string, std::string>& parts, std::string name, bool fail)
      : parts_(&parts), name_(std::move(name)) {
    if (fail) {
      setstate(std::ios::badbit);
    }
  }
  PartStream(const PartStream&) = delete;
  PartStream& operator=(const PartStream&) = delete;
  PartStream(PartStream&&) = delete;
  PartStream& operator=(PartStream&&) = delete;
  ~PartStream() override { (*parts_)[name_] = str(); }

 private:
  std::map<std::string, std::string>* parts_;
  std::string name_;
};

}  // namespace

std::uintmax_t FakeResultFiles::free_bytes(const std::filesystem::path& folder) const {
  if (fail_free) {
    throw IoError(folder.filename().string(), "cannot read the free space of the folder");
  }
  return free;
}

std::unique_ptr<std::ostream> FakeResultFiles::create_part(const std::filesystem::path& file) {
  if (fail_create) {
    throw IoError(file.filename().string(), "cannot open the file");
  }
  return std::make_unique<PartStream>(parts, file.filename().string(), fail_stream);
}

void FakeResultFiles::commit(const std::filesystem::path& file) {
  const std::string name = file.filename().string();
  if (fail_commit) {
    throw IoError(name, "cannot rename the file");
  }
  files[name] = parts[name];
  parts.erase(name);
  committed.push_back(name);
}

void FakeResultFiles::discard(const std::filesystem::path& file) noexcept {
  const std::string name = file.filename().string();
  parts.erase(name);
  discarded.push_back(name);
}

}  // namespace sagmal::testing
