// Tests of the .csrbin reader and writer (docs/architecture.md, 12.1). All
// files are in memory.

#include "sagmal/core/internal/csrbin.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <ios>
#include <istream>
#include <limits>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/types.hpp"
#include "support/csr_compare.hpp"
#include "support/failing_streambuf.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

NormalForm make_form(index_t n, std::vector<offset_t> row_ptr, std::vector<index_t> col_idx,
                     std::vector<weight_t> values = {}) {
  return NormalForm{CsrMatrix<pattern_t>(n, n, std::move(row_ptr), std::move(col_idx)),
                    std::move(values)};
}

// The base file of the mutations: 3 vertices, 5 entries, weighted, not
// symmetric. col_idx starts at byte 96, the values at byte 116.
NormalForm base_form() {
  return make_form(3, {0, 2, 3, 5}, {1, 2, 2, 0, 1}, {2.0, 6.0, 3.0, 4.0, 5.0});
}

NormalForm path2_form() { return make_form(2, {0, 1, 2}, {1, 0}); }

std::string to_bytes(const NormalForm& form) {
  std::ostringstream out(std::ios_base::binary);
  write_csrbin(out, form, "test.csrbin");
  return out.str();
}

CsrbinContent from_bytes(const std::string& bytes, ValueCheck check = ValueCheck::finite) {
  std::istringstream in(bytes, std::ios_base::binary);
  return read_csrbin(in, "test.csrbin", check);
}

template <class T>
void put(std::string& bytes, std::size_t at, T value) {
  std::memcpy(bytes.data() + at, &value, sizeof(T));
}

TEST(Csrbin, HeaderBytesGolden) {
  if constexpr (std::endian::native != std::endian::little) {
    GTEST_SKIP() << "the golden bytes are little-endian";
  }
  const std::string bytes = to_bytes(path2_form());
  const std::vector<unsigned char> expected{
      0x89, 0x43, 0x53, 0x52, 0x0D, 0x0A, 0x1A, 0x0A,  // magic
      0x01, 0x00, 0x00, 0x00, 0x04, 0x03, 0x02, 0x01,  // version, byte-order mark
      0x04, 0x08, 0x08, 0x00, 0x02, 0x00, 0x00, 0x00,  // sizes, reserved, flags
      0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // rows
      0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // cols
      0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // entries
      0x1c, 0x1c, 0x2c, 0xf9, 0xa2, 0xdb, 0xc3, 0xb7,  // graph hash b7c3dba2f92c1c1c
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // reserved
  };
  ASSERT_EQ(bytes.size(), 64U + 24U + 8U);
  for (std::size_t k = 0; k < expected.size(); ++k) {
    EXPECT_EQ(static_cast<unsigned char>(bytes[k]), expected[k]) << "byte " << k;
  }
}

struct RoundTripCase {
  std::string name;
  NormalForm form;
  bool symmetric = false;
};

class CsrbinRoundTrip : public ::testing::TestWithParam<RoundTripCase> {};

TEST_P(CsrbinRoundTrip, GivesTheSameForm) {
  const RoundTripCase& c = GetParam();
  const std::string bytes = to_bytes(c.form);
  const std::size_t values = c.form.values.empty() ? 0 : 8;
  EXPECT_EQ(bytes.size(), 64 + 8 * (static_cast<std::size_t>(c.form.structure.rows()) + 1) +
                              (4 + values) * static_cast<std::size_t>(c.form.structure.entries()));
  const CsrbinContent content = from_bytes(bytes);
  EXPECT_TRUE(testing::same_form(content.form, c.form));
  EXPECT_EQ(content.symmetric, c.symmetric);
  EXPECT_EQ(content.hash, graph_hash(c.form.structure, c.form.values));
}

std::vector<RoundTripCase> round_trip_cases() {
  return {
      {"pattern_triangle", make_form(3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1}), true},
      {"weighted_odd", base_form(), false},
      {"weighted_even_symmetric", make_form(2, {0, 1, 2}, {1, 0}, {-2.5, -2.5}), true},
      {"zero_vertices", NormalForm{}, true},
      {"vertices_without_entries", make_form(4, {0, 0, 0, 0, 0}, {}), true},
      {"non_symmetric_pattern_odd", make_form(3, {0, 1, 1, 1}, {2}), false},
  };
}

INSTANTIATE_TEST_SUITE_P(Csrbin, CsrbinRoundTrip, ::testing::ValuesIn(round_trip_cases()),
                         [](const auto& test_case) { return test_case.param.name; });

TEST(Csrbin, WriterRefusesNonNormal) {
  std::ostringstream out;
  const NormalForm not_square{CsrMatrix<pattern_t>(2, 3, {0, 1, 1}, {2}), {}};
  const NormalForm diagonal = make_form(2, {0, 1, 1}, {0});
  const NormalForm value_count = make_form(2, {0, 1, 2}, {1, 0}, {1.0});
  const NormalForm not_finite =
      make_form(2, {0, 1, 2}, {1, 0}, {1.0, std::numeric_limits<double>::quiet_NaN()});
  const NormalForm infinite =
      make_form(2, {0, 1, 2}, {1, 0}, {std::numeric_limits<double>::infinity(), 1.0});
  for (const NormalForm* form : {&not_square, &diagonal, &value_count, &not_finite, &infinite}) {
    EXPECT_THROW(write_csrbin(out, *form, "out.csrbin"), std::invalid_argument);
  }
  EXPECT_TRUE(out.str().empty());
}

TEST(Csrbin, WriterStreamFailure) {
  testing::FailingStreambuf buffer;
  buffer.fail_writes(true);
  std::ostream out(&buffer);
  try {
    write_csrbin(out, base_form(), "out.csrbin");
    FAIL() << "no error";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "out.csrbin: cannot write the file");
  }
}

TEST(Csrbin, WeightCheckOnlyWhenRequested) {
  const std::string bytes =
      to_bytes(make_form(3, {0, 2, 3, 5}, {1, 2, 2, 0, 1}, {2.0, -1.0, 3.0, 4.0, 5.0}));
  EXPECT_EQ(from_bytes(bytes).form.values[1], -1.0);
  try {
    static_cast<void>(from_bytes(bytes, ValueCheck::weight));
    FAIL() << "no error";
  } catch (const InputError& error) {
    EXPECT_EQ(error.kind(), PositionKind::byte);
    EXPECT_EQ(error.position(), 124U);
    EXPECT_STREQ(error.what(), "test.csrbin: byte 124: weight -1 is not an integer from 1 to 1024");
  }
  const std::string pattern = to_bytes(path2_form());
  EXPECT_NO_THROW(static_cast<void>(from_bytes(pattern, ValueCheck::weight)));
}

struct MutationCase {
  std::string name;
  std::function<void(std::string&)> mutate;
  std::optional<std::uint64_t> byte;  // no value: the error has no position
  std::string reason;
  ValueCheck check = ValueCheck::finite;
  bool symmetric_base = false;
};

class CsrbinRejects : public ::testing::TestWithParam<MutationCase> {};

TEST_P(CsrbinRejects, GivesByteAndReason) {
  const MutationCase& c = GetParam();
  std::string bytes = to_bytes(c.symmetric_base ? path2_form() : base_form());
  c.mutate(bytes);
  try {
    static_cast<void>(from_bytes(bytes, c.check));
    FAIL() << "no error";
  } catch (const InputError& error) {
    const std::string message = error.what();
    if (c.byte.has_value()) {
      EXPECT_EQ(error.kind(), PositionKind::byte);
      EXPECT_EQ(error.position(), *c.byte);
      const std::string prefix = "test.csrbin: byte " + std::to_string(*c.byte) + ": ";
      if (c.reason.empty()) {
        // A CSR defect: the text of find_csr_defect follows the byte.
        EXPECT_EQ(message.rfind(prefix, 0), 0U) << message;
        EXPECT_GT(message.size(), prefix.size()) << message;
      } else {
        EXPECT_EQ(message, prefix + c.reason);
      }
    } else {
      EXPECT_EQ(error.kind(), PositionKind::none);
      EXPECT_EQ(message, "test.csrbin: " + c.reason);
    }
  }
}

constexpr std::size_t col_at = 96;     // col_idx of the base file
constexpr std::size_t value_at = 116;  // values of the base file

std::vector<MutationCase> mutation_cases() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  return {
      {"size_0", [](std::string& b) { b.clear(); }, std::nullopt,
       "the file has 0 bytes; the header needs 64"},
      {"size_63", [](std::string& b) { b.resize(63); }, std::nullopt,
       "the file has 63 bytes; the header needs 64"},
      {"magic", [](std::string& b) { b[1] = 'X'; }, 0, "not a .csrbin file (wrong magic number)"},
      {"magic_crlf",
       [](std::string& b) {
         std::string converted;
         for (const char c : b) {
           if (c == '\n') {
             converted.push_back('\r');
           }
           converted.push_back(c);
         }
         b = converted;
       },
       0, "not a .csrbin file (wrong magic number)"},
      {"version_0", [](std::string& b) { put<std::uint32_t>(b, 8, 0); }, 8,
       "format version 0 is not supported (this reader: 1)"},
      {"version_2", [](std::string& b) { put<std::uint32_t>(b, 8, 2); }, 8,
       "format version 2 is not supported (this reader: 1)"},
      {"byte_order_swapped", [](std::string& b) { put<std::uint32_t>(b, 12, 0x04030201); }, 12,
       "the file has the other byte order; convert the Matrix Market file on this computer"},
      {"byte_order_swapped_with_version",
       [](std::string& b) {
         put<std::uint32_t>(b, 8, 0x01000000);
         put<std::uint32_t>(b, 12, 0x04030201);
       },
       12, "the file has the other byte order; convert the Matrix Market file on this computer"},
      {"byte_order_other", [](std::string& b) { put<std::uint32_t>(b, 12, 0x01020305); }, 12,
       "broken byte-order mark 0x01020305"},
      {"index_size_8", [](std::string& b) { b[16] = 8; }, 16,
       "index size 8 bytes; this build uses 4"},
      {"offset_size_4", [](std::string& b) { b[17] = 4; }, 17,
       "offset size 4 bytes; this build uses 8"},
      {"weight_size_4", [](std::string& b) { b[18] = 4; }, 18,
       "weight size 4 bytes; this build uses 8"},
      {"reserved_byte", [](std::string& b) { b[19] = 1; }, 19, "reserved byte is not zero"},
      {"flag_bit_2", [](std::string& b) { b[20] = static_cast<char>(b[20] | 4); }, 20,
       "unknown flag bits 0x00000004"},
      {"rows_negative", [](std::string& b) { put<std::int64_t>(b, 24, -1); }, 24,
       "rows -1 is negative"},
      {"rows_2_pow_31", [](std::string& b) { put<std::int64_t>(b, 24, std::int64_t{1} << 31); }, 24,
       "2147483648 rows; the limit is 2147483647"},
      {"cols_not_rows", [](std::string& b) { put<std::int64_t>(b, 32, 4); }, 32,
       "a graph must be square: 3 rows, 4 columns"},
      {"entries_negative", [](std::string& b) { put<std::int64_t>(b, 40, -1); }, 40,
       "entries -1 is negative"},
      {"entries_too_many", [](std::string& b) { put<std::int64_t>(b, 40, 7); }, 40,
       "7 entries are more than a graph with 3 vertices can have"},
      {"reserved_bytes", [](std::string& b) { b[60] = 1; }, 56, "reserved bytes are not zero"},
      {"one_byte_short", [](std::string& b) { b.pop_back(); }, std::nullopt,
       "the header gives 156 bytes; the file has 155 bytes"},
      {"one_byte_long", [](std::string& b) { b.push_back('\0'); }, std::nullopt,
       "the header gives 156 bytes; the file has 157 bytes"},
      {"huge_sizes",
       [](std::string& b) {
         const std::int64_t rows = 2147483647;
         put<std::int64_t>(b, 24, rows);
         put<std::int64_t>(b, 32, rows);
         put<std::int64_t>(b, 40, rows * (rows - 1));
       },
       std::nullopt,
       "the header gives more than 18446744073709551615 bytes; the file has 156 bytes"},
      {"row_ptr_0", [](std::string& b) { put<offset_t>(b, 64, 1); }, 64, ""},
      {"row_ptr_decreases", [](std::string& b) { put<offset_t>(b, 80, 1); }, 80, ""},
      {"row_ptr_last", [](std::string& b) { put<offset_t>(b, 88, 4); }, 88, ""},
      {"column_negative", [](std::string& b) { put<index_t>(b, col_at, -1); }, col_at, ""},
      {"column_rows", [](std::string& b) { put<index_t>(b, col_at, 3); }, col_at, ""},
      {"column_unsorted",
       [](std::string& b) {
         put<index_t>(b, col_at, 2);
         put<index_t>(b, col_at + 4, 1);
       },
       col_at + 4, ""},
      {"column_duplicate", [](std::string& b) { put<index_t>(b, col_at, 2); }, col_at + 4, ""},
      {"self_loop", [](std::string& b) { put<index_t>(b, col_at + 8, 1); }, col_at + 8,
       "row 1 has the self-loop (1, 1)"},
      {"value_nan", [nan](std::string& b) { put<double>(b, value_at + 8, nan); }, value_at + 8,
       "value 1 is not a finite number"},
      {"value_inf", [inf](std::string& b) { put<double>(b, value_at + 16, inf); }, value_at + 16,
       "value 2 is not a finite number"},
      {"value_zero_weight", [](std::string& b) { put<double>(b, value_at, 0.0); }, value_at,
       "weight 0 is not an integer from 1 to 1024", ValueCheck::weight},
      {"value_negative_weight", [](std::string& b) { put<double>(b, value_at + 32, -1.0); },
       value_at + 32, "weight -1 is not an integer from 1 to 1024", ValueCheck::weight},
      {"value_fraction_weight", [](std::string& b) { put<double>(b, value_at + 8, 2.5); },
       value_at + 8, "weight 2.5 is not an integer from 1 to 1024", ValueCheck::weight},
      {"value_too_large_weight", [](std::string& b) { put<double>(b, value_at + 16, 1025.0); },
       value_at + 16, "weight 1025 is not an integer from 1 to 1024", ValueCheck::weight},
      {"value_changed", [](std::string& b) { put<double>(b, value_at, 7.0); }, 48,
       "the graph hash in the header differs from the content; the file is damaged"},
      {"hash_changed", [](std::string& b) { b[48] = static_cast<char>(b[48] ^ 1); }, 48,
       "the graph hash in the header differs from the content; the file is damaged"},
      {"symmetric_set", [](std::string& b) { b[20] = static_cast<char>(b[20] | 2); }, 20,
       "the flag 'symmetric' is set, but the matrix is not symmetric"},
      {"symmetric_cleared", [](std::string& b) { b[20] = static_cast<char>(b[20] & ~2); }, 20,
       "the flag 'symmetric' is not set, but the matrix is symmetric", ValueCheck::finite, true},
  };
}

INSTANTIATE_TEST_SUITE_P(Csrbin, CsrbinRejects, ::testing::ValuesIn(mutation_cases()),
                         [](const auto& test_case) { return test_case.param.name; });

// A random weighted form. About one value in four is 0.0.
NormalForm random_form(Rng& rng) {
  EntryList list;
  list.vertices = static_cast<index_t>(2 + rng.below(5));
  const std::uint64_t count = 1 + rng.below(10);
  for (std::uint64_t k = 0; k < count; ++k) {
    list.rows.push_back(static_cast<index_t>(rng.below(static_cast<std::uint64_t>(list.vertices))));
    list.cols.push_back(static_cast<index_t>(rng.below(static_cast<std::uint64_t>(list.vertices))));
    list.values.push_back(rng.below(4) == 0 ? 0.0 : static_cast<double>(1 + rng.below(1000)) / 8.0);
  }
  return normalize(std::move(list)).form;
}

// The two one-bit changes that the reader cannot see (design 4.1). The first
// is the sign bit of a value 0.0, because the hash treats 0.0 and -0.0 the
// same. The second is the flag has_values (bit 0 of byte 20) of a graph with
// 0 entries, because such a graph has no values.
bool is_known_exception(const NormalForm& form, std::size_t bit) {
  const auto rows = static_cast<std::size_t>(form.structure.rows());
  const auto entries = static_cast<std::size_t>(form.structure.entries());
  constexpr std::size_t has_values_bit = 8 * std::size_t{20};  // bit 0 of byte 20
  if (entries == 0 && bit == has_values_bit) {
    return true;
  }
  const std::size_t value_bits = 8 * (64 + 8 * (rows + 1) + 4 * entries);
  if (bit < value_bits) {
    return false;
  }
  const std::size_t k = (bit - value_bits) / 64;
  const bool sign_bit = (bit - value_bits) % 64 == 63;  // little-endian file
  return sign_bit && k < form.values.size() && form.values[k] == 0.0;
}

TEST(Csrbin, PropertyEveryPrefixRefused) {
  for (const NormalForm& form : {base_form(), path2_form()}) {
    const std::string bytes = to_bytes(form);
    for (std::size_t length = 0; length < bytes.size(); ++length) {
      SCOPED_TRACE("length=" + std::to_string(length));
      EXPECT_THROW(static_cast<void>(from_bytes(bytes.substr(0, length))), InputError);
    }
  }
}

TEST(Csrbin, PropertyEveryBitFlipRefused) {
  for (std::size_t s = 0; s < 4; ++s) {
    const std::uint64_t seed = testing::test_seeds[s];
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    const NormalForm form = random_form(rng);
    const std::string bytes = to_bytes(form);
    ASSERT_NO_THROW(static_cast<void>(from_bytes(bytes)));
    for (std::size_t bit = 0; bit < 8 * bytes.size(); ++bit) {
      std::string flipped = bytes;
      flipped[bit / 8] = static_cast<char>(flipped[bit / 8] ^ (1 << (bit % 8)));
      if (is_known_exception(form, bit)) {
        EXPECT_NO_THROW(static_cast<void>(from_bytes(flipped))) << "bit " << bit;
        continue;
      }
      try {
        static_cast<void>(from_bytes(flipped));
        ADD_FAILURE() << "bit " << bit << " is not refused";
      } catch (const InputError& error) {
        // The flip is refused. Each refusal names the file.
        EXPECT_EQ(std::string(error.what()).rfind("test.csrbin: ", 0), 0U);
      }
    }
  }
}

// The two known exceptions of the one-bit rule, as fixed inputs. The content
// stays the same: a zero keeps its value, and an empty graph has no values.
TEST(Csrbin, KnownExceptionsOfTheOneBitRule) {
  std::string zero = to_bytes(make_form(2, {0, 1, 2}, {1, 0}, {0.0, 0.0}));
  const std::size_t value_base = 64 + 8 * 3 + 4 * 2;
  zero[value_base + 7] = static_cast<char>(zero[value_base + 7] ^ 0x80);
  const CsrbinContent signed_zero = from_bytes(zero);
  EXPECT_EQ(signed_zero.form.values.at(0), 0.0);
  EXPECT_TRUE(std::signbit(signed_zero.form.values.at(0)));

  std::string empty = to_bytes(make_form(2, {0, 0, 0}, {}));
  empty[20] = static_cast<char>(empty[20] ^ 1);
  const CsrbinContent no_entries = from_bytes(empty);
  EXPECT_EQ(no_entries.form.structure.entries(), 0);
  EXPECT_TRUE(no_entries.form.values.empty());
}

// A seekable stream buffer whose reads stop after `limit` bytes.
class ShortReadBuffer final : public std::streambuf {
 public:
  ShortReadBuffer(std::string data, std::size_t limit) : data_(std::move(data)), limit_(limit) {}

 protected:
  pos_type seekoff(off_type offset, std::ios_base::seekdir dir,
                   std::ios_base::openmode /*mode*/) override {
    const auto size = static_cast<off_type>(data_.size());
    off_type base = 0;
    if (dir == std::ios_base::end) {
      base = size;
    } else if (dir == std::ios_base::cur) {
      base = static_cast<off_type>(position_);
    }
    return seekpos(pos_type(base + offset), std::ios_base::in);
  }

  pos_type seekpos(pos_type position, std::ios_base::openmode /*mode*/) override {
    const auto target = static_cast<off_type>(position);
    if (target < 0 || target > static_cast<off_type>(data_.size())) {
      return {off_type(-1)};
    }
    position_ = static_cast<std::size_t>(target);
    setg(nullptr, nullptr, nullptr);
    return position;
  }

  int_type underflow() override {
    if (position_ >= limit_ || position_ >= data_.size()) {
      return traits_type::eof();
    }
    current_ = data_[position_++];
    setg(&current_, &current_, &current_ + 1);
    return traits_type::to_int_type(current_);
  }

 private:
  std::string data_;
  std::size_t limit_;
  std::size_t position_ = 0;
  char current_ = 0;
};

TEST(Csrbin, ReadFailureIsIoError) {
  testing::FailingStreambuf not_seekable(to_bytes(base_form()));
  std::istream unseekable(&not_seekable);
  try {
    static_cast<void>(read_csrbin(unseekable, "test.csrbin", ValueCheck::finite));
    FAIL() << "no error";
  } catch (const IoError& error) {
    EXPECT_STREQ(error.what(), "test.csrbin: cannot determine the file size");
  }
  for (const std::size_t limit : {std::size_t{10}, std::size_t{100}, std::size_t{150}}) {
    SCOPED_TRACE("limit=" + std::to_string(limit));
    ShortReadBuffer buffer(to_bytes(base_form()), limit);
    std::istream in(&buffer);
    try {
      static_cast<void>(read_csrbin(in, "test.csrbin", ValueCheck::finite));
      ADD_FAILURE() << "no error";
    } catch (const IoError& error) {
      EXPECT_STREQ(error.what(), "test.csrbin: read failed");
    }
  }
}

}  // namespace
}  // namespace sagmal
