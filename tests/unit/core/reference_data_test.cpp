// Tests of the reference data file (docs/architecture.md, 12.2). All input
// is in memory.

#include "sagmal/core/internal/reference_data.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/text.hpp"
#include "support/failing_streambuf.hpp"
#include "support/memory_opener.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

constexpr std::uint64_t test_hash = 0x0123456789abcdefULL;
const std::string header = "sagmal-reference 1\ngraph_hash 0123456789abcdef\nseed 1\n";

ReferenceData parse(const std::string& content, std::uint64_t expected = test_hash) {
  std::istringstream in(content);
  return parse_reference_data(in, "test.ref", expected);
}

std::string blocks(std::size_t count, std::string_view first = "") {
  std::string result;
  for (std::size_t k = 0; k < count; ++k) {
    result += " ";
    result += (k == 0 && !first.empty()) ? std::string(first) : text::format_hex16(k + 1);
  }
  return result;
}

std::string write(const ReferenceData& data) {
  std::ostringstream out;
  write_reference_data(out, data, "out.ref");
  return out.str();
}

TEST(Reference, ParsesAllKinds) {
  const ReferenceData data = parse(header + "triangles count int -12\nrsb lambda real 2.5e-3\n" +
                                   "spmv plus-times/none fingerprint 6" + blocks(64) + "\n");
  EXPECT_EQ(data.size(), 3U);
  EXPECT_EQ(data.integer("triangles", "count"), -12);
  EXPECT_EQ(data.real("rsb", "lambda"), 2.5e-3);
  const Fingerprint& fingerprint = data.fingerprint("spmv", "plus-times/none");
  EXPECT_EQ(fingerprint.entries, 6);
  for (std::size_t k = 0; k < fingerprint_blocks; ++k) {
    EXPECT_EQ(fingerprint.blocks[k], k + 1);
  }
}

TEST(Reference, CommentsBlankLinesCrlf) {
  const ReferenceData data = parse(
      "  sagmal-reference\t1  \r\ngraph_hash 0123456789abcdef\r\nseed 7\r\n# c\r\n\r\n \t\r\n"
      "  # indented comment\r\n\tspmv  a\tint 3 \r\n# end");
  EXPECT_EQ(data.size(), 1U);
  EXPECT_EQ(data.integer("spmv", "a"), 3);
  EXPECT_EQ(data.seed(), 7U);
}

TEST(Reference, Getters) {
  const ReferenceData data = parse(header + "spmv a int 1\nspmv b real 0.5\n");
  EXPECT_EQ(data.graph_hash(), test_hash);
  EXPECT_EQ(data.seed(), 1U);
  EXPECT_TRUE(data.contains("spmv", "a"));
  EXPECT_TRUE(data.contains("spmv", "b"));
  EXPECT_FALSE(data.contains("spmv", "c"));
  EXPECT_FALSE(data.contains("spgemm", "a"));
  EXPECT_EQ(data.size(), 2U);
  const ReferenceData empty(5, 6);
  EXPECT_EQ(empty.graph_hash(), 5U);
  EXPECT_EQ(empty.seed(), 6U);
  EXPECT_EQ(empty.size(), 0U);
}

TEST(Reference, MissingRecordOutOfRange) {
  const ReferenceData data = parse(header + "spmv a int 1\n");
  try {
    static_cast<void>(data.integer("spmv", "x"));
    FAIL() << "no error";
  } catch (const std::out_of_range& error) {
    EXPECT_STREQ(error.what(), "test.ref: no record 'spmv x'");
  }
  const ReferenceData memory(1, 1);
  EXPECT_THROW(static_cast<void>(memory.real("a", "b")), std::out_of_range);
}

TEST(Reference, WrongKindInputErrorWithLine) {
  const ReferenceData data = parse(header + "spmv a int 1\nrsb lambda real 3\n");
  try {
    static_cast<void>(data.integer("rsb", "lambda"));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(error.kind(), PositionKind::line);
    EXPECT_EQ(error.position(), 5U);
    EXPECT_STREQ(error.what(), "test.ref:5: record 'rsb lambda' has the kind 'real', not 'int'");
  }
  EXPECT_THROW(static_cast<void>(data.fingerprint("spmv", "a")), InputError);
  EXPECT_THROW(static_cast<void>(data.real("spmv", "a")), InputError);
}

TEST(Reference, SeedIsNotChecked) {
  const ReferenceData data =
      parse("sagmal-reference 1\ngraph_hash 0123456789abcdef\nseed 18446744073709551615\n");
  EXPECT_EQ(data.seed(), 18446744073709551615ULL);
}

struct RejectCase {
  std::string name;
  std::string content;
  std::uint64_t line = 0;
  std::string reason;
  std::uint64_t expected = test_hash;
};

class ReferenceRejects : public ::testing::TestWithParam<RejectCase> {};

TEST_P(ReferenceRejects, GivesLineAndReason) {
  const RejectCase& c = GetParam();
  try {
    static_cast<void>(parse(c.content, c.expected));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(error.kind(), PositionKind::line);
    EXPECT_EQ(error.position(), c.line);
    EXPECT_EQ(std::string(error.what()), "test.ref:" + std::to_string(c.line) + ": " + c.reason);
  }
}

std::vector<RejectCase> reject_cases() {
  const std::string hash_line = "graph_hash 0123456789abcdef\n";
  return {
      {"r01_empty", "", 1, "the file is empty; 'sagmal-reference 1' is expected"},
      {"r02_wrong_word", "sagmal-ref 1\n", 1, "the first line must be 'sagmal-reference 1'"},
      {"r02_no_version", "sagmal-reference\n", 1, "the first line must be 'sagmal-reference 1'"},
      {"r02_three_fields", "sagmal-reference 1 x\n", 1,
       "the first line must be 'sagmal-reference 1'"},
      {"r03_version_2", "sagmal-reference 2\n", 1,
       "format version 2 is not supported (this reader: 1)"},
      {"r02_version_leading_zero", "sagmal-reference 01\n", 1,
       "the first line must be 'sagmal-reference 1'"},
      {"r04_missing", "sagmal-reference 1\n", 2, "'graph_hash <16 hex digits>' is expected"},
      {"r04_wrong_word", "sagmal-reference 1\nhash 0123456789abcdef\n", 2,
       "'graph_hash <16 hex digits>' is expected"},
      {"r05_15_digits", "sagmal-reference 1\ngraph_hash 0123456789abcde\n", 2,
       "graph hash '0123456789abcde' must have 16 lower-case hex digits"},
      {"r05_17_digits", "sagmal-reference 1\ngraph_hash 0123456789abcdef0\n", 2,
       "graph hash '0123456789abcdef0' must have 16 lower-case hex digits"},
      {"r05_upper_case", "sagmal-reference 1\ngraph_hash 0123456789ABCDEF\n", 2,
       "graph hash '0123456789ABCDEF' must have 16 lower-case hex digits"},
      {"r05_letter_g", "sagmal-reference 1\ngraph_hash 0123456789abcdeg\n", 2,
       "graph hash '0123456789abcdeg' must have 16 lower-case hex digits"},
      {"r06_mismatch", header, 2,
       "graph_hash 0123456789abcdef is not the hash 1ffd722f18ffb733 of the graph; the file "
       "belongs to another graph",
       0x1ffd722f18ffb733ULL},
      {"r07_missing", "sagmal-reference 1\n" + hash_line, 3,
       "'seed <unsigned integer>' is expected"},
      {"r07_wrong_word", "sagmal-reference 1\n" + hash_line + "# seed 1\n", 3,
       "'seed <unsigned integer>' is expected"},
      {"r08_negative", "sagmal-reference 1\n" + hash_line + "seed -1\n", 3,
       "seed '-1' is not an unsigned 64-bit integer"},
      {"r08_overflow", "sagmal-reference 1\n" + hash_line + "seed 18446744073709551616\n", 3,
       "seed '18446744073709551616' is not an unsigned 64-bit integer"},
      {"r09_few_fields", header + "spmv a int\n", 4, "a record needs part, key, kind and value"},
      {"r10_bad_part", header + "SpMV a int 1\n", 4, "part name 'SpMV' is not valid"},
      {"r11_bad_key", header + "spmv a!b int 1\n", 4, "key 'a!b' is not valid"},
      {"r12_unknown_kind", header + "spmv a vector 1\n", 4,
       "kind 'vector' is not known (known: int, real, fingerprint)"},
      {"r13_int_two_values", header + "spmv a int 1 2\n", 4, "kind 'int' needs 1 value; found 2"},
      {"r13_real_two_values", header + "spmv a real 1 2\n", 4,
       "kind 'real' needs 1 value; found 2"},
      {"r14_int_fraction", header + "spmv a int 1.5\n", 4, "value '1.5' is not an integer"},
      {"r14_int_overflow", header + "spmv a int 9223372036854775808\n", 4,
       "value '9223372036854775808' is out of the int64 range"},
      {"r15_real_nan", header + "spmv a real nan\n", 4, "value 'nan' is not a decimal number"},
      {"r15_real_overflow", header + "spmv a real 1e400\n", 4,
       "value '1e400' is out of the range of double"},
      {"r16_63_hashes", header + "spmv a fingerprint 6" + blocks(63) + "\n", 4,
       "a fingerprint needs the number of entries and 64 block hashes; found 63 hashes"},
      {"r16_65_hashes", header + "spmv a fingerprint 6" + blocks(65) + "\n", 4,
       "a fingerprint needs the number of entries and 64 block hashes; found 65 hashes"},
      {"r17_negative_entries", header + "spmv a fingerprint -1" + blocks(64) + "\n", 4,
       "number of entries '-1' is not an unsigned integer"},
      {"r17_entries_too_large",
       header + "spmv a fingerprint 9223372036854775808" + blocks(64) + "\n", 4,
       "number of entries '9223372036854775808' is larger than 9223372036854775807"},
      {"r17_entries_above_uint64",
       header + "spmv a fingerprint 18446744073709551616" + blocks(64) + "\n", 4,
       "number of entries '18446744073709551616' is larger than 9223372036854775807"},
      {"r18_bad_block", header + "spmv a fingerprint 6" + blocks(64, "0123456789ABCDEF") + "\n", 4,
       "block hash '0123456789ABCDEF' must have 16 lower-case hex digits"},
      {"r19_repeat", header + "spmv a int 1\n# c\nspmv a real 2\n", 6,
       "record 'spmv a' is already on line 4"},
      {"r20_control_byte", header + "spmv a int 1\a\n", 4, "unexpected byte 0x07"},
      {"r20_control_byte_in_comment", header + "# \x01\n", 4, "unexpected byte 0x01"},
      {"r21_long_line", header + "#" + std::string(65536, 'x') + "\n", 4,
       "the line is longer than 65536 bytes"},
  };
}

INSTANTIATE_TEST_SUITE_P(Reference, ReferenceRejects, ::testing::ValuesIn(reject_cases()),
                         [](const auto& test_case) { return test_case.param.name; });

TEST(Reference, WriterOutputExact) {
  ReferenceData data(test_hash, 42);
  Fingerprint fingerprint;
  fingerprint.entries = 6;
  for (std::size_t k = 0; k < fingerprint_blocks; ++k) {
    fingerprint.blocks[k] = k + 1;
  }
  data.add_real("triangles", "ratio", 0.1);
  data.add_integer("triangles", "count", -3);
  data.add_fingerprint("spmv", "plus-times/none", fingerprint);
  data.add_real("rsb", "lambda", 1e21);
  const std::string expected =
      "sagmal-reference 1\ngraph_hash 0123456789abcdef\nseed 42\n"
      "rsb lambda real 1e+21\n"
      "spmv plus-times/none fingerprint 6" +
      blocks(64) +
      "\n"
      "triangles count int -3\n"
      "triangles ratio real 0.10000000000000001\n";
  EXPECT_EQ(write(data), expected);
}

TEST(Reference, WriterRefusesBadNamesDuplicateNonFinite) {
  ReferenceData data(1, 1);
  EXPECT_THROW(data.add_integer("SpMV", "a", 1), std::invalid_argument);
  EXPECT_THROW(data.add_integer("spmv", "a b", 1), std::invalid_argument);
  EXPECT_THROW(data.add_real("spmv", "", 1.0), std::invalid_argument);
  EXPECT_THROW(data.add_fingerprint("", "a", Fingerprint{}), std::invalid_argument);
  data.add_integer("spmv", "a", 1);
  EXPECT_THROW(data.add_integer("spmv", "a", 2), std::invalid_argument);
  EXPECT_THROW(data.add_real("spmv", "a", 2.0), std::invalid_argument);
  EXPECT_THROW(data.add_fingerprint("spmv", "a", Fingerprint{}), std::invalid_argument);
  EXPECT_THROW(data.add_real("spmv", "b", std::numeric_limits<double>::quiet_NaN()),
               std::invalid_argument);
  EXPECT_THROW(data.add_real("spmv", "c", std::numeric_limits<double>::infinity()),
               std::invalid_argument);
  Fingerprint negative;
  negative.entries = -1;
  EXPECT_THROW(data.add_fingerprint("spmv", "d", negative), std::invalid_argument);
  EXPECT_EQ(data.size(), 1U);
  EXPECT_EQ(data.integer("spmv", "a"), 1);
}

TEST(Reference, WriterStreamFailureIsIoError) {
  testing::FailingStreambuf buffer;
  buffer.fail_writes(true);
  std::ostream out(&buffer);
  try {
    write_reference_data(out, ReferenceData(1, 1), "out.ref");
    FAIL() << "no error";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "out.ref: cannot write the file");
  }
}

std::uint64_t bits_of(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

TEST(Reference, PropertyWriteParseRoundTrip) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    ReferenceData data(rng.next(), rng.next());
    std::vector<double> reals;
    for (int k = 0; k < 20; ++k) {
      double real = 0.0;
      do {
        const std::uint64_t bits = rng.next();
        std::memcpy(&real, &bits, sizeof(real));
      } while (!std::isfinite(real));
      reals.push_back(real);
      data.add_real("p" + std::to_string(k % 3), "r" + std::to_string(k), real);
      data.add_integer("p" + std::to_string(k % 3), "i" + std::to_string(k),
                       static_cast<std::int64_t>(rng.next()));
    }
    Fingerprint fingerprint;
    fingerprint.entries = static_cast<offset_t>(rng.below(1000000));
    for (auto& block : fingerprint.blocks) {
      block = rng.next();
    }
    data.add_fingerprint("spmv", "f", fingerprint);
    const ReferenceData back = parse(write(data), data.graph_hash());
    EXPECT_EQ(back.seed(), data.seed());
    EXPECT_EQ(back.size(), data.size());
    for (int k = 0; k < 20; ++k) {
      const std::string part = "p" + std::to_string(k % 3);
      EXPECT_EQ(bits_of(back.real(part, "r" + std::to_string(k))),
                bits_of(reals[static_cast<std::size_t>(k)]));
      EXPECT_EQ(back.integer(part, "i" + std::to_string(k)),
                data.integer(part, "i" + std::to_string(k)));
    }
    EXPECT_EQ(back.fingerprint("spmv", "f"), fingerprint);
    EXPECT_EQ(write(back), write(data));
  }
}

TEST(ReferencePathFor, StemDotRef) {
  EXPECT_EQ(reference_path_for("data/suite/graph.mtx"),
            std::filesystem::path("data/suite/graph.ref"));
  EXPECT_EQ(reference_path_for("graph.csrbin"), std::filesystem::path("graph.ref"));
  EXPECT_EQ(reference_path_for("a/b.c.mtx"), std::filesystem::path("a/b.c.ref"));
}

TEST(FileReader, ReadIfExistsAbsentGivesNoValue) {
  testing::MemoryOpener opener;
  opener.add_file("suite/g.ref", header + "spmv a int 4\n");
  const FileReferenceDataReader reader(opener);
  EXPECT_FALSE(reader.read_if_exists("suite/other.ref", test_hash).has_value());
  const auto data = reader.read_if_exists("suite/g.ref", test_hash);
  if (!data.has_value()) {
    FAIL() << "the file exists";
  }
  EXPECT_EQ(data->integer("spmv", "a"), 4);
}

TEST(FileReader, ReadAbsentIsIoError) {
  const testing::MemoryOpener opener;
  const FileReferenceDataReader reader(opener);
  try {
    static_cast<void>(reader.read("suite/absent.ref", test_hash));
    FAIL() << "no error";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "absent.ref: the file does not exist");
  }
}

TEST(FileReader, BrokenFileNamesTheFileOnly) {
  testing::MemoryOpener opener;
  opener.add_file("suite/g.ref", "sagmal-reference 3\n");
  const FileReferenceDataReader reader(opener);
  try {
    static_cast<void>(reader.read_if_exists("suite/g.ref", test_hash));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_STREQ(error.what(), "g.ref:1: format version 3 is not supported (this reader: 1)");
  }
}

}  // namespace
}  // namespace sagmal
