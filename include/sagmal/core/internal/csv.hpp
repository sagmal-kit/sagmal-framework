// The CSV writer (docs/decisions.md, ADR-004, points 8 and 10).

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sagmal {

// One field of a row. Kind::empty: an empty field ("does not apply"). Only
// the member of the kind has a value; the others keep their defaults.
// A plain struct, not a std::variant: nvcc 12.2 (the minimum CUDA version,
// ADR-007, point 2) with libstdc++ 12 in C++20 mode cannot destroy a
// std::variant with a std::string alternative.
struct CsvField {
  enum class Kind : std::uint8_t { empty, integer, unsigned_integer, real, text };

  Kind kind = Kind::empty;
  std::int64_t integer = 0;
  std::uint64_t unsigned_integer = 0;
  double real = 0.0;
  std::string text;

  CsvField() = default;
  // Implicit, as the alternatives of a variant: a value of another type is
  // ambiguous and does not compile.
  CsvField(std::int64_t value) : kind(Kind::integer), integer(value) {}
  CsvField(std::uint64_t value) : kind(Kind::unsigned_integer), unsigned_integer(value) {}
  CsvField(double value) : kind(Kind::real), real(value) {}
  CsvField(std::string value) : kind(Kind::text), text(std::move(value)) {}

  friend bool operator==(const CsvField& lhs, const CsvField& rhs) = default;
};

inline constexpr std::string_view csv_line_end = "\r\n";

[[nodiscard]] std::string format_csv_field(const CsvField& field);
// Steps 1 and 2 of a text field (docs/architecture.md, 12.5): each maximal
// invalid part of a UTF-8 sequence becomes '?', and each control byte
// becomes a space. Thus the result has no TAB, CR or LF. The worker channel
// uses it for its fields (13.6).
[[nodiscard]] std::string csv_field_text(std::string_view text);
// The column names joined with ','. std::invalid_argument: an empty list, a
// name that is not names::is_column, or a name two times.
[[nodiscard]] std::string csv_header_line(std::span<const std::string> columns);
// The formatted fields joined with ','. Without the line end.
[[nodiscard]] std::string csv_row_line(std::span<const CsvField> fields);
// "k=v;k=v" in the given order. std::invalid_argument: a key that is not
// names::is_column, a value with ';', '=' or a control byte.
[[nodiscard]] std::string format_extra(std::span<const std::pair<std::string, std::string>> pairs);

// The adapter for result rows. The worker channel is not CSV
// (docs/architecture.md, 13.6); the supervisor writes the rows of a worker
// with a writer of this file.
class ResultWriter {
 public:
  virtual ~ResultWriter() = default;
  virtual void write_row(std::span<const CsvField> row) = 0;
};

enum class CsvHeader : std::uint8_t { write, omit };

// Writes to standard output or to a stream that a caller owns.
class CsvStreamWriter final : public ResultWriter {
 public:
  // The columns: not empty, each names::is_column, no name two times; else
  // std::invalid_argument. CsvHeader::write writes the header line now.
  CsvStreamWriter(std::ostream& out, std::string target, std::vector<std::string> columns,
                  CsvHeader header);
  // std::invalid_argument: the field count is not the column count. Builds
  // the line, makes one write, flushes and checks the stream:
  // IoError(target, "cannot write a row").
  void write_row(std::span<const CsvField> row) override;
  [[nodiscard]] std::span<const std::string> columns() const noexcept;

 private:
  std::ostream* out_;
  std::string target_;
  std::vector<std::string> columns_;
};

enum class AppendCheck : std::uint8_t { write_header, append };

// A pure check of an existing file. An empty stream: write_header. Else the
// first line (one trailing CR removed, limit 64 KiB) must equal header_line,
// and the last byte must be LF. Throws InputError.
[[nodiscard]] AppendCheck check_existing_csv(std::istream& existing, std::string_view target,
                                             std::string_view header_line);

// The file of --csv. It is the only code that opens the result file. It runs
// check_existing_csv only for an existing regular file. Another existing file
// (a named pipe, /dev/stdout) gets the header without a check.
class CsvFileWriter final : public ResultWriter {
 public:
  CsvFileWriter(const std::filesystem::path& file, std::vector<std::string> columns);
  void write_row(std::span<const CsvField> row) override;

 private:
  std::ofstream out_;  // opened with std::ios::binary | std::ios::app
  std::unique_ptr<CsvStreamWriter> writer_;
};

}  // namespace sagmal
