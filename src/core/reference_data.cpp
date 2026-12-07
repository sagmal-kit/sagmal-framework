// The reference data file, format version 1 (docs/architecture.md, 12.2).

#include "sagmal/core/internal/reference_data.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/names.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {
namespace {

using Fields = std::vector<std::string_view>;
using Value = RecordValue;

constexpr std::string_view memory_source = "<memory>";

std::string_view kind_word(RecordKind kind) {
  switch (kind) {
    case RecordKind::integer:
      return "int";
    case RecordKind::real:
      return "real";
    case RecordKind::fingerprint:
      break;
  }
  return "fingerprint";
}

std::string record_name(std::string_view part, std::string_view key) {
  std::string result(part);
  result.push_back(' ');
  result.append(key);
  return result;
}

// Reads the lines of one file. Each line is checked for control bytes.
class Lines {
 public:
  Lines(std::istream& in, std::string_view source) : reader_(in, std::string(source)) {}

  [[nodiscard]] bool next() { return reader_.next(); }

  // Reads the line `number` of the header, or fails with `missing`.
  void header_line(std::uint64_t number, const std::string& missing) {
    if (!next()) {
      throw InputError(reader_.source(), PositionKind::line, number, missing);
    }
  }

  [[nodiscard]] const Fields& fields() const noexcept { return reader_.fields(); }
  [[nodiscard]] std::uint64_t number() const noexcept { return reader_.number(); }
  [[nodiscard]] std::string_view source() const noexcept { return reader_.source(); }

  [[noreturn]] void fail(const std::string& reason) const { reader_.fail(reason); }

 private:
  text::FieldLineReader reader_;
};

void read_version_line(Lines& lines) {
  if (!lines.next()) {
    throw InputError(lines.source(), PositionKind::line, 1,
                     "the file is empty; 'sagmal-reference 1' is expected");
  }
  const Fields& f = lines.fields();
  const auto version = f.size() == 2 ? text::parse_uint64(f[1]) : text::Parsed<std::uint64_t>{};
  if (f.size() != 2 || f[0] != "sagmal-reference" || !version.ok()) {
    lines.fail("the first line must be 'sagmal-reference 1'");
  }
  if (version.value != 1) {
    lines.fail("format version " + text::format_uint(version.value) +
               " is not supported (this reader: 1)");
  }
  // The grammar of line 1 has the literal word '1', so '01' is refused.
  if (f[1] != "1") {
    lines.fail("the first line must be 'sagmal-reference 1'");
  }
}

std::uint64_t read_hash_line(Lines& lines, std::uint64_t expected) {
  const std::string missing = "'graph_hash <16 hex digits>' is expected";
  lines.header_line(2, missing);
  const Fields& f = lines.fields();
  if (f.size() != 2 || f[0] != "graph_hash") {
    lines.fail(missing);
  }
  const auto hash = text::parse_hex16(f[1]);
  if (!hash.ok()) {
    lines.fail("graph hash " + text::quoted(f[1]) + " must have 16 lower-case hex digits");
  }
  if (hash.value != expected) {
    lines.fail("graph_hash " + text::format_hex16(hash.value) + " is not the hash " +
               text::format_hex16(expected) + " of the graph; the file belongs to another graph");
  }
  return hash.value;
}

std::uint64_t read_seed_line(Lines& lines) {
  const std::string missing = "'seed <unsigned integer>' is expected";
  lines.header_line(3, missing);
  const Fields& f = lines.fields();
  if (f.size() != 2 || f[0] != "seed") {
    lines.fail(missing);
  }
  const auto seed = text::parse_uint64(f[1]);
  if (!seed.ok()) {
    lines.fail("seed " + text::quoted(f[1]) + " is not an unsigned 64-bit integer");
  }
  return seed.value;
}

void check_value_count(const Lines& lines, std::string_view kind, std::size_t found) {
  if (found != 1) {
    lines.fail("kind '" + std::string(kind) + "' needs 1 value; found " + text::format_uint(found));
  }
}

Value parse_int_value(const Lines& lines) {
  const Fields& f = lines.fields();
  check_value_count(lines, "int", f.size() - 3);
  const auto value = text::parse_int64(f[3]);
  if (value.status == text::ParseStatus::syntax) {
    lines.fail("value " + text::quoted(f[3]) + " is not an integer");
  }
  if (value.status == text::ParseStatus::range) {
    lines.fail("value " + text::quoted(f[3]) + " is out of the int64 range");
  }
  return value.value;
}

Value parse_real_value(const Lines& lines) {
  const Fields& f = lines.fields();
  check_value_count(lines, "real", f.size() - 3);
  const auto value = text::parse_real(f[3]);
  if (value.status == text::ParseStatus::syntax) {
    lines.fail("value " + text::quoted(f[3]) + " is not a decimal number");
  }
  if (value.status == text::ParseStatus::range) {
    lines.fail("value " + text::quoted(f[3]) + " is out of the range of double");
  }
  return value.value;
}

Value parse_fingerprint_value(const Lines& lines) {
  const Fields& f = lines.fields();
  if (f.size() != 4 + fingerprint_blocks) {
    lines.fail("a fingerprint needs the number of entries and 64 block hashes; found " +
               text::format_uint(f.size() - 4) + " hashes");
  }
  // The grammar is an integer in 0..2^63 - 1, the range of offset_t.
  const auto entries = text::parse_uint64(f[3]);
  if (entries.status == text::ParseStatus::syntax) {
    lines.fail("number of entries " + text::quoted(f[3]) + " is not an unsigned integer");
  }
  if (!entries.ok() ||
      entries.value > static_cast<std::uint64_t>(std::numeric_limits<offset_t>::max())) {
    lines.fail("number of entries " + text::quoted(f[3]) + " is larger than " +
               text::format_int(std::numeric_limits<offset_t>::max()));
  }
  Fingerprint fingerprint;
  fingerprint.entries = static_cast<offset_t>(entries.value);
  for (std::size_t k = 0; k < fingerprint_blocks; ++k) {
    const auto block = text::parse_hex16(f[4 + k]);
    if (!block.ok()) {
      lines.fail("block hash " + text::quoted(f[4 + k]) + " must have 16 lower-case hex digits");
    }
    fingerprint.blocks[k] = block.value;
  }
  return fingerprint;
}

// Parses the record on the current line: part, key, kind and payload.
Value parse_record_value(const Lines& lines) {
  const Fields& f = lines.fields();
  if (f.size() < 4) {
    lines.fail("a record needs part, key, kind and value");
  }
  if (!names::is_part(f[0])) {
    lines.fail("part name " + text::quoted(f[0]) + " is not valid");
  }
  if (!names::is_key(f[1])) {
    lines.fail("key " + text::quoted(f[1]) + " is not valid");
  }
  if (f[2] == "int") {
    return parse_int_value(lines);
  }
  if (f[2] == "real") {
    return parse_real_value(lines);
  }
  if (f[2] == "fingerprint") {
    return parse_fingerprint_value(lines);
  }
  lines.fail("kind " + text::quoted(f[2]) + " is not known (known: int, real, fingerprint)");
}

void check_names(std::string_view part, std::string_view key) {
  if (!names::is_part(part)) {
    throw std::invalid_argument("part name " + text::quoted(part) + " is not valid");
  }
  if (!names::is_key(key)) {
    throw std::invalid_argument("key " + text::quoted(key) + " is not valid");
  }
}

}  // namespace

ReferenceData::ReferenceData(std::uint64_t graph_hash, std::uint64_t seed)
    : graph_hash_(graph_hash), seed_(seed), source_(memory_source) {}

std::uint64_t ReferenceData::graph_hash() const noexcept { return graph_hash_; }

std::uint64_t ReferenceData::seed() const noexcept { return seed_; }

void ReferenceData::add_integer(std::string_view part, std::string_view key, std::int64_t value) {
  check_names(part, key);
  if (!records_.emplace(record_name(part, key), Record{value, 0}).second) {
    throw std::invalid_argument("record '" + record_name(part, key) + "' is given two times");
  }
}

void ReferenceData::add_real(std::string_view part, std::string_view key, double value) {
  check_names(part, key);
  if (!std::isfinite(value)) {
    throw std::invalid_argument("record '" + record_name(part, key) + "': the value is not finite");
  }
  if (!records_.emplace(record_name(part, key), Record{value, 0}).second) {
    throw std::invalid_argument("record '" + record_name(part, key) + "' is given two times");
  }
}

void ReferenceData::add_fingerprint(std::string_view part, std::string_view key,
                                    const Fingerprint& value) {
  check_names(part, key);
  // The reader refuses a negative number of entries, so the writer must not
  // write one.
  if (value.entries < 0) {
    throw std::invalid_argument("record '" + record_name(part, key) +
                                "': the number of entries is negative");
  }
  if (!records_.emplace(record_name(part, key), Record{value, 0}).second) {
    throw std::invalid_argument("record '" + record_name(part, key) + "' is given two times");
  }
}

bool ReferenceData::contains(std::string_view part, std::string_view key) const {
  return records_.find(record_name(part, key)) != records_.end();
}

namespace {

// The value of the record if it has the wanted kind, or an error.
template <class Map>
const RecordValue& find_record(const Map& records, const std::string& source, std::string_view part,
                               std::string_view key, RecordKind wanted) {
  const std::string name = record_name(part, key);
  const auto found = records.find(name);
  if (found == records.end()) {
    throw std::out_of_range(source + ": no record '" + name + "'");
  }
  const RecordValue& value = found->second.value;
  if (value.kind != wanted) {
    const std::string reason = "record '" + name + "' has the kind '" +
                               std::string(kind_word(value.kind)) + "', not '" +
                               std::string(kind_word(wanted)) + "'";
    if (found->second.line == 0) {
      throw InputError(source, reason);
    }
    throw InputError(source, PositionKind::line, found->second.line, reason);
  }
  return value;
}

}  // namespace

std::int64_t ReferenceData::integer(std::string_view part, std::string_view key) const {
  return find_record(records_, source_, part, key, RecordKind::integer).integer;
}

double ReferenceData::real(std::string_view part, std::string_view key) const {
  return find_record(records_, source_, part, key, RecordKind::real).real;
}

const Fingerprint& ReferenceData::fingerprint(std::string_view part, std::string_view key) const {
  return find_record(records_, source_, part, key, RecordKind::fingerprint).fingerprint;
}

std::size_t ReferenceData::size() const noexcept { return records_.size(); }

ReferenceData parse_reference_data(std::istream& in, std::string_view source,
                                   std::uint64_t expected_graph_hash) {
  Lines lines(in, source);
  read_version_line(lines);
  const std::uint64_t hash = read_hash_line(lines, expected_graph_hash);
  const std::uint64_t seed = read_seed_line(lines);
  ReferenceData data(hash, seed);
  data.source_ = std::string(source);
  while (lines.next()) {
    const Fields& f = lines.fields();
    if (f.empty() || f.front().front() == '#') {
      continue;
    }
    const Value value = parse_record_value(lines);
    const std::string name = record_name(f[0], f[1]);
    const auto found = data.records_.find(name);
    if (found != data.records_.end()) {
      lines.fail("record '" + name + "' is already on line " +
                 text::format_uint(found->second.line));
    }
    data.records_.emplace(name, ReferenceData::Record{value, lines.number()});
  }
  return data;
}

void write_reference_data(std::ostream& out, const ReferenceData& data, std::string_view target) {
  std::string content = "sagmal-reference 1\ngraph_hash " + text::format_hex16(data.graph_hash()) +
                        "\nseed " + text::format_uint(data.seed()) + "\n";
  for (const auto& [name, record] : data.records_) {
    content += name;
    content += ' ';
    content += kind_word(record.value.kind);
    switch (record.value.kind) {
      case RecordKind::integer:
        content += " " + text::format_int(record.value.integer);
        break;
      case RecordKind::real:
        content += " " + text::format_real(record.value.real);
        break;
      case RecordKind::fingerprint:
        content += " " + text::format_int(record.value.fingerprint.entries);
        for (const std::uint64_t block : record.value.fingerprint.blocks) {
          content += " " + text::format_hex16(block);
        }
        break;
    }
    content += '\n';
  }
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.flush();
  if (!out) {
    throw IoError(target, "cannot write the file");
  }
}

std::filesystem::path reference_path_for(const std::filesystem::path& graph_file) {
  std::filesystem::path result = graph_file;
  result.replace_extension(".ref");
  return result;
}

FileReferenceDataReader::FileReferenceDataReader(const InputOpener& opener) : opener_(&opener) {}

ReferenceData FileReferenceDataReader::read(const std::filesystem::path& file,
                                            std::uint64_t expected_graph_hash) const {
  if (!opener_->exists(file)) {
    throw IoError(display_name(file), "the file does not exist");
  }
  const std::unique_ptr<std::istream> in = opener_->open(file);
  return parse_reference_data(*in, display_name(file), expected_graph_hash);
}

std::optional<ReferenceData> FileReferenceDataReader::read_if_exists(
    const std::filesystem::path& file, std::uint64_t expected_graph_hash) const {
  if (!opener_->exists(file)) {
    return std::nullopt;
  }
  return read(file, expected_graph_hash);
}

}  // namespace sagmal
