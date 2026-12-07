// The CSV writer (docs/decisions.md, ADR-004, points 8 and 10).

#include "sagmal/core/internal/csv.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <memory>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/names.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal {

namespace {

constexpr std::size_t header_limit = 65536;

bool is_control(char c) noexcept {
  const auto byte = static_cast<unsigned char>(c);
  return byte < 0x20U || byte == 0x7FU;
}

std::string format_text(std::string_view text) {
  std::string clean = csv_field_text(text);
  if (clean.find_first_of(",\"") == std::string::npos) {
    return clean;
  }
  std::string quoted;
  quoted.reserve(clean.size() + 2);
  quoted.push_back('"');
  for (const char c : clean) {
    if (c == '"') {
      quoted.push_back('"');
    }
    quoted.push_back(c);
  }
  quoted.push_back('"');
  return quoted;
}

// Reads one byte. False at the end of the stream. A failure of the stream
// gives IoError.
bool read_byte(std::istream& in, std::string_view target, char& c) {
  if (in.get(c)) {
    return true;
  }
  if (in.bad()) {
    throw IoError(target, "read failed");
  }
  return false;
}

// The last byte of the stream, which is not empty. `last` is the last byte
// read so far. The function seeks to the end. A stream that cannot seek is
// read to its end.
char last_byte(std::istream& in, std::string_view target, char last) {
  in.clear();
  in.seekg(-1, std::ios::end);
  if (in) {
    char c = 0;
    if (!read_byte(in, target, c)) {
      throw IoError(target, "read failed");
    }
    return c;
  }
  in.clear();
  char c = 0;
  while (read_byte(in, target, c)) {
    last = c;
  }
  return last;
}

}  // namespace

std::string csv_field_text(std::string_view text) {
  std::string clean = text::valid_utf8(text);
  for (char& c : clean) {
    if (is_control(c)) {
      c = ' ';
    }
  }
  return clean;
}

std::string format_csv_field(const CsvField& field) {
  switch (field.kind) {
    case CsvField::Kind::empty:
      return {};
    case CsvField::Kind::integer:
      return text::format_int(field.integer);
    case CsvField::Kind::unsigned_integer:
      return text::format_uint(field.unsigned_integer);
    case CsvField::Kind::real:
      return text::format_real(field.real);
    case CsvField::Kind::text:
      return format_text(field.text);
  }
  throw std::logic_error("format_csv_field: unknown field kind");
}

std::string csv_header_line(std::span<const std::string> columns) {
  if (columns.empty()) {
    throw std::invalid_argument("the CSV header has no columns");
  }
  std::string line;
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const std::string& name = columns[i];
    if (!names::is_column(name)) {
      throw std::invalid_argument(text::quoted(name) + " is not a valid CSV column name");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (columns[j] == name) {
        throw std::invalid_argument("the CSV column '" + name + "' is given two times");
      }
    }
    if (i > 0) {
      line.push_back(',');
    }
    line += name;
  }
  return line;
}

std::string csv_row_line(std::span<const CsvField> fields) {
  std::string line;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    if (i > 0) {
      line.push_back(',');
    }
    line += format_csv_field(fields[i]);
  }
  return line;
}

std::string format_extra(std::span<const std::pair<std::string, std::string>> pairs) {
  std::string text;
  for (const auto& [key, value] : pairs) {
    if (!names::is_column(key)) {
      throw std::invalid_argument(text::quoted(key) + " is not a valid extra key");
    }
    for (const char c : value) {
      if (c == ';' || c == '=' || is_control(c)) {
        throw std::invalid_argument("the extra value of '" + key +
                                    "' contains ';', '=' or a control byte");
      }
    }
    if (!text.empty()) {
      text.push_back(';');
    }
    text += key;
    text.push_back('=');
    text += value;
  }
  return text;
}

CsvStreamWriter::CsvStreamWriter(std::ostream& out, std::string target,
                                 std::vector<std::string> columns, CsvHeader header)
    : out_(&out), target_(std::move(target)), columns_(std::move(columns)) {
  std::string line = csv_header_line(columns_);
  if (header == CsvHeader::write) {
    line += csv_line_end;
    out_->write(line.data(), static_cast<std::streamsize>(line.size()));
    out_->flush();
    if (!*out_) {
      throw IoError(target_, "cannot write the header");
    }
  }
}

void CsvStreamWriter::write_row(std::span<const CsvField> row) {
  if (row.size() != columns_.size()) {
    throw std::invalid_argument("the row has " + std::to_string(row.size()) +
                                " fields; the CSV has " + std::to_string(columns_.size()) +
                                " columns");
  }
  std::string line = csv_row_line(row);
  line += csv_line_end;
  out_->write(line.data(), static_cast<std::streamsize>(line.size()));
  out_->flush();
  if (!*out_) {
    throw IoError(target_, "cannot write a row");
  }
}

std::span<const std::string> CsvStreamWriter::columns() const noexcept { return columns_; }

AppendCheck check_existing_csv(std::istream& existing, std::string_view target,
                               std::string_view header_line) {
  std::string first;
  char c = 0;
  if (!read_byte(existing, target, c)) {
    return AppendCheck::write_header;
  }
  while (c != '\n') {
    if (first.size() > header_limit) {
      throw InputError(target, PositionKind::line, 1,
                       "the line is longer than " + std::to_string(header_limit) + " bytes");
    }
    first.push_back(c);
    if (!read_byte(existing, target, c)) {
      break;
    }
  }
  std::string_view line = first;
  if (!line.empty() && line.back() == '\r') {
    line.remove_suffix(1);
  }
  if (line.size() > header_limit) {
    throw InputError(target, PositionKind::line, 1,
                     "the line is longer than " + std::to_string(header_limit) + " bytes");
  }
  if (line != header_line) {
    throw InputError(target, PositionKind::line, 1,
                     "the header differs from the columns of this run; use another file");
  }
  if (last_byte(existing, target, c) != '\n') {
    throw InputError(target, "the last row is not complete; repair or remove the file");
  }
  return AppendCheck::append;
}

CsvFileWriter::CsvFileWriter(const std::filesystem::path& file, std::vector<std::string> columns) {
  const std::string name = display_name(file);
  const std::string header_line = csv_header_line(columns);
  std::error_code error;
  const std::filesystem::file_status status = std::filesystem::status(file, error);
  if (error && status.type() != std::filesystem::file_type::not_found) {
    throw IoError(name, "cannot check the file");
  }
  if (std::filesystem::is_directory(status)) {
    throw IoError(name, "cannot open the file");
  }
  CsvHeader header = CsvHeader::write;
  // Only a regular file can hold the rows of an earlier run. Another existing
  // file, for example a named pipe or /dev/stdout, gets the header without a
  // check, because a read from it can block for ever.
  if (std::filesystem::is_regular_file(status)) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
      throw IoError(name, "cannot open the file");
    }
    if (check_existing_csv(in, name, header_line) == AppendCheck::append) {
      header = CsvHeader::omit;
    }
  }
  out_.open(file, std::ios::binary | std::ios::app);
  if (!out_) {
    throw IoError(name, "cannot open the file");
  }
  writer_ = std::make_unique<CsvStreamWriter>(out_, name, std::move(columns), header);
}

void CsvFileWriter::write_row(std::span<const CsvField> row) { writer_->write_row(row); }

}  // namespace sagmal
