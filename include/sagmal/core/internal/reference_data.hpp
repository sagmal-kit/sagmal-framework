// The reference data file, format version 1 (docs/architecture.md, 11.6).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <istream>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>

#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

inline constexpr std::size_t fingerprint_blocks = 64;  // docs/architecture.md, 11.5

struct Fingerprint {
  offset_t entries = 0;
  std::array<std::uint64_t, fingerprint_blocks> blocks{};
  friend bool operator==(const Fingerprint& lhs, const Fingerprint& rhs) = default;
};

// The file words: int, real, fingerprint.
enum class RecordKind : std::uint8_t { integer, real, fingerprint };

// The value of one record. Only the member of the kind has a value; the
// others keep their defaults.
// A plain struct, not a std::variant: the framework uses no std::variant,
// because nvcc 12.2 (the minimum CUDA version, ADR-007, point 2) with
// libstdc++ 12 in C++20 mode cannot destroy one with a non-trivial
// alternative.
struct RecordValue {
  RecordKind kind = RecordKind::integer;
  std::int64_t integer = 0;
  double real = 0.0;
  Fingerprint fingerprint;

  RecordValue() = default;
  // Implicit, as the alternatives of a variant.
  RecordValue(std::int64_t value) : integer(value) {}
  RecordValue(double value) : kind(RecordKind::real), real(value) {}
  RecordValue(const Fingerprint& value) : kind(RecordKind::fingerprint), fingerprint(value) {}
};

class ReferenceData;

// Throws InputError(source, line, reason), also for a graph hash other than
// the expected one.
[[nodiscard]] ReferenceData parse_reference_data(std::istream& in, std::string_view source,
                                                 std::uint64_t expected_graph_hash);

// The records of one reference data file.
class ReferenceData {
 public:
  ReferenceData(std::uint64_t graph_hash, std::uint64_t seed);

  [[nodiscard]] std::uint64_t graph_hash() const noexcept;
  [[nodiscard]] std::uint64_t seed() const noexcept;

  // Throw std::invalid_argument: a bad part or key (names::), a pair that
  // exists already, a real that is not finite.
  void add_integer(std::string_view part, std::string_view key, std::int64_t value);
  void add_real(std::string_view part, std::string_view key, double value);
  void add_fingerprint(std::string_view part, std::string_view key, const Fingerprint& value);

  [[nodiscard]] bool contains(std::string_view part, std::string_view key) const;
  // Missing record: std::out_of_range("<source>: no record '<part> <key>'");
  // the caller asks contains() first. Record of another kind:
  // InputError(source, line, "record '<part> <key>' has the kind 'real', not 'int'").
  [[nodiscard]] std::int64_t integer(std::string_view part, std::string_view key) const;
  [[nodiscard]] double real(std::string_view part, std::string_view key) const;
  [[nodiscard]] const Fingerprint& fingerprint(std::string_view part, std::string_view key) const;
  [[nodiscard]] std::size_t size() const noexcept;

 private:
  friend ReferenceData parse_reference_data(std::istream& in, std::string_view source,
                                            std::uint64_t expected_graph_hash);
  friend void write_reference_data(std::ostream& out, const ReferenceData& data,
                                   std::string_view target);

  struct Record {
    RecordValue value;
    std::uint64_t line = 0;  // 0: added in code
  };

  std::uint64_t graph_hash_;
  std::uint64_t seed_;
  std::string source_;                                  // for messages; "<memory>" if added in code
  std::map<std::string, Record, std::less<>> records_;  // key "<part> <key>"; sorted
};

// Writes the header and the records sorted by "<part> <key>". IoError on a
// stream failure.
void write_reference_data(std::ostream& out, const ReferenceData& data, std::string_view target);

// "<folder>/<stem>.ref" next to the graph file.
[[nodiscard]] std::filesystem::path reference_path_for(const std::filesystem::path& graph_file);

// The adapter for reference data files (docs/architecture.md, section 3,
// rule 5).
class ReferenceDataReader {
 public:
  virtual ~ReferenceDataReader() = default;
  // The file must exist (--reference): IoError if it does not.
  [[nodiscard]] virtual ReferenceData read(const std::filesystem::path& file,
                                           std::uint64_t expected_graph_hash) const = 0;
  // No value means only "the file does not exist" (the normal state: the
  // checks give skip, ADR-008, point 7).
  [[nodiscard]] virtual std::optional<ReferenceData> read_if_exists(
      const std::filesystem::path& file, std::uint64_t expected_graph_hash) const = 0;
};

class FileReferenceDataReader final : public ReferenceDataReader {
 public:
  explicit FileReferenceDataReader(const InputOpener& opener);
  [[nodiscard]] ReferenceData read(const std::filesystem::path& file,
                                   std::uint64_t expected_graph_hash) const override;
  [[nodiscard]] std::optional<ReferenceData> read_if_exists(
      const std::filesystem::path& file, std::uint64_t expected_graph_hash) const override;

 private:
  const InputOpener* opener_;
};

}  // namespace sagmal
