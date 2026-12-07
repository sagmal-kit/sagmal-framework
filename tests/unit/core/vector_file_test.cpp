// Tests of the vector file (docs/architecture.md, 13.21) and of the matrix
// file (15.6.2, 15.6.5). All input is in memory.

#include "sagmal/core/internal/vector_file.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "support/failing_streambuf.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

std::uint64_t word(std::int64_t value) { return static_cast<std::uint64_t>(value); }

// A random value word for the field k of an entry of the kind.
std::uint64_t random_word(Rng& rng, VectorKind kind, std::size_t k) {
  const bool real = kind == VectorKind::real || (kind == VectorKind::real_int && k == 0);
  if (real) {
    return canonical_bits(static_cast<double>(static_cast<std::int64_t>(rng.next())) /
                          static_cast<double>(1 + rng.below(1000)));
  }
  if (kind == VectorKind::mask) {
    return rng.below(256);
  }
  return rng.next();
}

std::string write(const VectorView& view) {
  std::ostringstream out;
  write_vector_file(out, view, "y.txt");
  return out.str();
}

VectorFile read(const std::string& content, KeptValues kept = KeptValues::allow) {
  std::istringstream in(content);
  return read_vector_file(in, "y.txt", kept);
}

std::string read_error(const std::string& content, KeptValues kept = KeptValues::allow) {
  try {
    static_cast<void>(read(content, kept));
  } catch (const InputError& error) {
    return error.what();
  }
  return "no error";
}

TEST(VectorKind, NamesAndWords) {
  EXPECT_EQ(vector_kind_name(VectorKind::real), "real");
  EXPECT_EQ(vector_kind_name(VectorKind::integer), "int");
  EXPECT_EQ(vector_kind_name(VectorKind::int_int), "int-int");
  EXPECT_EQ(vector_kind_name(VectorKind::real_int), "real-int");
  EXPECT_EQ(vector_kind_name(VectorKind::mask), "mask");
  for (const VectorKind kind : {VectorKind::real, VectorKind::integer, VectorKind::int_int,
                                VectorKind::real_int, VectorKind::mask}) {
    EXPECT_EQ(vector_kind_from_name(vector_kind_name(kind)), kind);
  }
  EXPECT_EQ(vector_kind_from_name("integer"), std::nullopt);
  EXPECT_EQ(vector_kind_words(VectorKind::real), 1);
  EXPECT_EQ(vector_kind_words(VectorKind::int_int), 2);
  EXPECT_EQ(vector_kind_words(VectorKind::real_int), 2);
  EXPECT_EQ(vector_kind_words(VectorKind::mask), 1);
}

TEST(VectorFile, WritesRealsShortestAndZeroForMinusZero) {
  const std::vector<std::uint64_t> words{canonical_bits(-17.0), canonical_bits(0.5),
                                         0x8000000000000000ULL, canonical_bits(0.1),
                                         canonical_bits(-1.7976931348623157e308)};
  EXPECT_EQ(write(VectorView{VectorKind::real, words, {}}),
            "sagmal-vector 1 real 5\n0 -17\n1 0.5\n2 0\n3 0.1\n4 -1.7976931348623157e+308\n");
}

TEST(VectorFile, WritesEachKind) {
  const std::vector<std::uint64_t> ints{word(-9223372036854775807LL - 1), word(2147483647)};
  EXPECT_EQ(write(VectorView{VectorKind::integer, ints, {}}),
            "sagmal-vector 1 int 2\n0 -9223372036854775808\n1 2147483647\n");
  const std::vector<std::uint64_t> pairs{word(6), word(459103344), word(-4), word(-2147483648LL)};
  EXPECT_EQ(write(VectorView{VectorKind::int_int, pairs, {}}),
            "sagmal-vector 1 int-int 2\n0 6 459103344\n1 -4 -2147483648\n");
  const std::vector<std::uint64_t> weights{canonical_bits(2048.5), word(0)};
  EXPECT_EQ(write(VectorView{VectorKind::real_int, weights, {}}),
            "sagmal-vector 1 real-int 1\n0 2048.5 0\n");
  const std::vector<std::uint64_t> mask{0, 1, 255};
  EXPECT_EQ(write(VectorView{VectorKind::mask, mask, {}}),
            "sagmal-vector 1 mask 3\n0 0\n1 1\n2 255\n");
  EXPECT_EQ(write(VectorView{VectorKind::real, {}, {}}), "sagmal-vector 1 real 0\n");
}

TEST(VectorFile, KeptRowsAreDots) {
  const std::vector<std::uint64_t> pairs{word(1), word(2), word(3), word(4), word(5), word(6)};
  const std::vector<std::uint8_t> kept{0, 1, 0};
  const std::string text = write(VectorView{VectorKind::int_int, pairs, kept});
  EXPECT_EQ(text, "sagmal-vector 1 int-int 3\n0 1 2\n1 .\n2 5 6\n");
  const VectorFile file = read(text);
  EXPECT_EQ(file.kind, VectorKind::int_int);
  EXPECT_EQ(file.length, 3);
  EXPECT_EQ(file.words, (std::vector<std::uint64_t>{1, 2, 0, 0, 5, 6}));
  EXPECT_EQ(file.kept, (std::vector<std::uint8_t>{0, 1, 0}));
}

TEST(VectorFile, ReadsCommentsBlankLinesCrlfAndBlanks) {
  const VectorFile file = read(
      "sagmal-vector 1 real-int 2\r\n# x of max-weight-index\r\n\r\n  0\t-3.5  7 \r\n1 1e3 -1\n");
  EXPECT_EQ(file.words, (std::vector<std::uint64_t>{canonical_bits(-3.5), word(7),
                                                    canonical_bits(1000.0), word(-1)}));
  EXPECT_EQ(file.kept, (std::vector<std::uint8_t>{0, 0}));
  EXPECT_EQ(file.view().words.size(), 4U);
}

TEST(VectorFile, MinusZeroReadsAsZeroWord) {
  const VectorFile file = read("sagmal-vector 1 real 1\n0 -0\n");
  EXPECT_EQ(file.words, (std::vector<std::uint64_t>{0}));
}

TEST(VectorFile, PropertyRoundTripEachKind) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (const VectorKind kind : {VectorKind::real, VectorKind::integer, VectorKind::int_int,
                                  VectorKind::real_int, VectorKind::mask}) {
      const auto width = static_cast<std::size_t>(vector_kind_words(kind));
      const std::size_t length = rng.below(40);
      std::vector<std::uint64_t> words;
      std::vector<std::uint8_t> kept;
      for (std::size_t i = 0; i < length; ++i) {
        const bool dot = rng.below(4) == 0;
        kept.push_back(dot ? 1 : 0);
        for (std::size_t k = 0; k < width; ++k) {
          words.push_back(dot ? 0 : random_word(rng, kind, k));
        }
      }
      const VectorView view{kind, words, kept};
      const std::string text = write(view);
      const VectorFile file = read(text);
      EXPECT_EQ(file.kind, kind);
      EXPECT_EQ(static_cast<std::size_t>(file.length), length);
      EXPECT_EQ(file.words, words) << text;
      EXPECT_EQ(file.kept, kept);
      EXPECT_EQ(write(file.view()), text);
      EXPECT_LE(text.size(), vector_file_size_limit(kind, static_cast<index_t>(length)));
    }
  }
}

TEST(VectorFile, SizeLimitHoldsForLongestValues) {
  const std::vector<std::uint64_t> pairs{canonical_bits(-2.2250738585072014e-308),
                                         word(-9223372036854775807LL - 1)};
  const std::string text = write(VectorView{VectorKind::real_int, pairs, {}});
  EXPECT_LE(text.size(), vector_file_size_limit(VectorKind::real_int, 1));
  EXPECT_EQ(vector_file_size_limit(VectorKind::mask, 0), 64U);
}

TEST(VectorFile, BrokenFiles) {
  const std::string real2 = "sagmal-vector 1 real 2\n";
  EXPECT_EQ(read_error(""), "y.txt:1: the file is empty; 'sagmal-vector 1' is expected");
  EXPECT_EQ(read_error("sagmal-vector 2 real 1\n0 1\n"),
            "y.txt:1: format version 2 is not supported (this reader: 1)");
  EXPECT_EQ(read_error("# comment\nsagmal-vector 1 real 0\n"),
            "y.txt:1: the first line must be 'sagmal-vector 1 <kind> <length>'");
  EXPECT_EQ(read_error("sagmal-vector 1 real\n"),
            "y.txt:1: the first line must be 'sagmal-vector 1 <kind> <length>'");
  EXPECT_EQ(read_error("sagmal-vector 1 double 1\n0 1\n"),
            "y.txt:1: unknown kind 'double'; use real, int, int-int, real-int or mask");
  EXPECT_EQ(read_error("sagmal-vector 1 real -1\n"),
            "y.txt:1: length '-1' is not an integer from 0 to 2147483647");
  EXPECT_EQ(read_error("sagmal-vector 1 real 2147483648\n"),
            "y.txt:1: length '2147483648' is not an integer from 0 to 2147483647");
  EXPECT_EQ(read_error(real2 + "1 1\n0 1\n"), "y.txt:2: index 0 is missing");
  EXPECT_EQ(read_error(real2 + "0 1\n0 1\n"), "y.txt:3: index 0 occurs two times");
  EXPECT_EQ(read_error("sagmal-vector 1 real 3\n0 1\n1 1\n0 1\n"),
            "y.txt:4: index 0 is not in ascending order");
  EXPECT_EQ(read_error(real2 + "0 1\n1 1\n2 1\n"),
            "y.txt:4: the file has more entries than its length 2");
  EXPECT_EQ(read_error(real2 + "0 1\n"),
            "y.txt:3: the file ends after 1 of 2 entries; index 1 is missing");
  EXPECT_EQ(read_error(real2 + "x 1\n"), "y.txt:2: index 'x' is not an integer");
  EXPECT_EQ(read_error(real2 + "0 nan\n"), "y.txt:2: value 'nan' is not a real number");
  EXPECT_EQ(read_error(real2 + "0 1e400\n"),
            "y.txt:2: value '1e400' is out of the range of double");
  EXPECT_EQ(read_error("sagmal-vector 1 int 1\n0 1.5\n"), "y.txt:2: value '1.5' is not an integer");
  EXPECT_EQ(read_error("sagmal-vector 1 int 1\n0 9223372036854775808\n"),
            "y.txt:2: value '9223372036854775808' is out of the range of int64");
  EXPECT_EQ(read_error("sagmal-vector 1 mask 1\n0 256\n"),
            "y.txt:2: mask value 256 is not an integer from 0 to 255");
  EXPECT_EQ(read_error("sagmal-vector 1 mask 1\n0 -1\n"),
            "y.txt:2: mask value -1 is not an integer from 0 to 255");
  EXPECT_EQ(read_error("sagmal-vector 1 int-int 1\n0 1\n"),
            "y.txt:2: the entry has 2 fields, expected 3 for the kind 'int-int'");
  EXPECT_EQ(read_error(real2 + "0 1 2\n"),
            "y.txt:2: the entry has 3 fields, expected 2 for the kind 'real'");
  EXPECT_EQ(read_error(real2 + "0 1\r2\n1 1\n"), "y.txt:2: unexpected byte 0x0d");
  EXPECT_EQ(read_error(real2 + "0 1\x07\n"), "y.txt:2: unexpected byte 0x07");
  EXPECT_EQ(read_error("sagmal-vector 1 real 1\n0 .\n", KeptValues::refuse),
            "y.txt:2: the value '.' is valid only in an expected file or a result file");
}

TEST(VectorFile, WriterRefusesBadViews) {
  const std::vector<std::uint64_t> three{1, 2, 3};
  EXPECT_THROW(write(VectorView{VectorKind::int_int, three, {}}), std::invalid_argument);
  const std::vector<std::uint8_t> two_flags{0, 0};
  EXPECT_THROW(write(VectorView{VectorKind::integer, three, two_flags}), std::invalid_argument);
  const std::vector<std::uint64_t> big_mask{256};
  EXPECT_THROW(write(VectorView{VectorKind::mask, big_mask, {}}), std::invalid_argument);
}

TEST(VectorFile, StreamFailureIsIoError) {
  testing::FailingStreambuf buffer;
  buffer.fail_writes(true);
  std::ostream out(&buffer);
  const std::vector<std::uint64_t> words{1};
  EXPECT_THROW(write_vector_file(out, VectorView{VectorKind::integer, words, {}}, "y.txt"),
               IoError);
}

// ---- The matrix file (15.6.2) ----

std::string write_matrix(const MatrixView& view) {
  std::ostringstream out;
  write_matrix_file(out, view, "m.txt");
  return out.str();
}

MatrixFile read_matrix(const std::string& content, KeptValues kept = KeptValues::allow) {
  std::istringstream in(content);
  return read_matrix_file(in, "m.txt", kept);
}

std::string matrix_error(const std::string& content, KeptValues kept = KeptValues::allow) {
  try {
    static_cast<void>(read_matrix(content, kept));
  } catch (const InputError& error) {
    return error.what();
  }
  return "no error";
}

// A view of plain vectors; the kind empty means pattern.
struct MatrixData {
  std::optional<VectorKind> kind;
  index_t rows = 0;
  index_t cols = 0;
  std::vector<offset_t> row_ptr;
  std::vector<index_t> col_idx;
  std::vector<std::uint64_t> words;
  std::vector<std::uint8_t> kept;
  [[nodiscard]] MatrixView view() const {
    return MatrixView{kind, rows, cols, row_ptr, col_idx, words, kept};
  }
};

TEST(MatrixFile, KindNames) {
  EXPECT_EQ(matrix_kind_name(VectorKind::real), "real");
  EXPECT_EQ(matrix_kind_name(VectorKind::integer), "int");
  EXPECT_EQ(matrix_kind_name(std::nullopt), "pattern");
}

TEST(MatrixFile, RoundTripReal) {
  const MatrixData m{VectorKind::real,
                     2,
                     3,
                     {0, 2, 3},
                     {0, 2, 1},
                     {canonical_bits(-1.5), 0x8000000000000000ULL, canonical_bits(0.1)},
                     {}};
  const std::string text = write_matrix(m.view());
  EXPECT_EQ(text, "sagmal-matrix 1 real 2 3\n0 0 -1.5\n0 2 0\n1 1 0.1\n");
  EXPECT_EQ(matrix_file_size(m.view()), text.size());
  const MatrixFile file = read_matrix(text);
  EXPECT_EQ(file.kind, VectorKind::real);
  EXPECT_EQ(file.rows, 2);
  EXPECT_EQ(file.cols, 3);
  EXPECT_EQ(file.row_ptr, m.row_ptr);
  EXPECT_EQ(file.col_idx, m.col_idx);
  // -0.0 reads back as the word 0 (the zero rule of 11.5).
  EXPECT_EQ(file.words, (std::vector<std::uint64_t>{canonical_bits(-1.5), 0, canonical_bits(0.1)}));
  EXPECT_EQ(file.kept, (std::vector<std::uint8_t>{0, 0, 0}));
}

TEST(MatrixFile, RoundTripIntWithKeptValues) {
  const MatrixData m{VectorKind::integer,
                     3,
                     2,
                     {0, 1, 1, 3},
                     {1, 0, 1},
                     {word(-9223372036854775807LL - 1), 0, word(42)},
                     {0, 1, 0}};
  const std::string text = write_matrix(m.view());
  EXPECT_EQ(text, "sagmal-matrix 1 int 3 2\n0 1 -9223372036854775808\n2 0 .\n2 1 42\n");
  EXPECT_EQ(matrix_file_size(m.view()), text.size());
  const MatrixFile file = read_matrix(text);
  EXPECT_EQ(file.kind, VectorKind::integer);
  EXPECT_EQ(file.row_ptr, m.row_ptr);  // the empty row 1
  EXPECT_EQ(file.col_idx, m.col_idx);
  EXPECT_EQ(file.words, m.words);
  EXPECT_EQ(file.kept, m.kept);
  EXPECT_EQ(write_matrix(file.view()), text);
}

TEST(MatrixFile, RoundTripPattern) {
  const MatrixData m{std::nullopt, 2, 2, {0, 0, 2}, {0, 1}, {}, {}};
  const std::string text = write_matrix(m.view());
  EXPECT_EQ(text, "sagmal-matrix 1 pattern 2 2\n1 0\n1 1\n");
  EXPECT_EQ(matrix_file_size(m.view()), text.size());
  const MatrixFile file = read_matrix(text);
  EXPECT_EQ(file.kind, std::nullopt);
  EXPECT_EQ(file.row_ptr, m.row_ptr);
  EXPECT_EQ(file.col_idx, m.col_idx);
  EXPECT_TRUE(file.words.empty());
  EXPECT_TRUE(file.kept.empty());
  EXPECT_EQ(write_matrix(file.view()), text);
}

TEST(MatrixFile, EmptyMatrices) {
  const MatrixData none{VectorKind::real, 0, 0, {0}, {}, {}, {}};
  EXPECT_EQ(write_matrix(none.view()), "sagmal-matrix 1 real 0 0\n");
  const MatrixFile file = read_matrix("sagmal-matrix 1 int 3 0\n");
  EXPECT_EQ(file.rows, 3);
  EXPECT_EQ(file.cols, 0);
  EXPECT_EQ(file.row_ptr, (std::vector<offset_t>{0, 0, 0, 0}));
  EXPECT_TRUE(file.col_idx.empty());
}

TEST(MatrixFile, ReadsCommentsBlankLinesCrlfAndBlanks) {
  const MatrixFile file = read_matrix(
      "sagmal-matrix 1 real 2 2\r\n# the mask of square\r\n\r\n  0\t1  -3.5 \r\n1 0 1e3\n");
  EXPECT_EQ(file.row_ptr, (std::vector<offset_t>{0, 1, 2}));
  EXPECT_EQ(file.col_idx, (std::vector<index_t>{1, 0}));
  EXPECT_EQ(file.words, (std::vector<std::uint64_t>{canonical_bits(-3.5), canonical_bits(1000.0)}));
}

TEST(MatrixFile, BrokenHeaders) {
  EXPECT_EQ(matrix_error(""), "m.txt:1: the file is empty; 'sagmal-matrix 1' is expected");
  EXPECT_EQ(matrix_error("sagmal-matrix 2 real 1 1\n"),
            "m.txt:1: format version 2 is not supported (this reader: 1)");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 real 1\n"),
            "m.txt:1: the first line must be 'sagmal-matrix 1 <kind> <rows> <cols>'");
  EXPECT_EQ(matrix_error("sagmal-vector 1 real 1 1\n"),
            "m.txt:1: the first line must be 'sagmal-matrix 1 <kind> <rows> <cols>'");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 mask 1 1\n"),
            "m.txt:1: unknown kind 'mask'; use real, int or pattern");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 real -1 1\n"),
            "m.txt:1: rows '-1' is not an integer from 0 to 2147483647");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 real 1 2147483648\n"),
            "m.txt:1: cols '2147483648' is not an integer from 0 to 2147483647");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 real 1 x\n"),
            "m.txt:1: cols 'x' is not an integer from 0 to 2147483647");
}

TEST(MatrixFile, BrokenEntries) {
  const std::string real = "sagmal-matrix 1 real 2 3\n";
  EXPECT_EQ(matrix_error(real + "0 2 1\n0 1 1\n"), "m.txt:3: entry (0, 1) is not after (0, 2)");
  EXPECT_EQ(matrix_error(real + "1 0 1\n0 2 1\n"), "m.txt:3: entry (0, 2) is not after (1, 0)");
  EXPECT_EQ(matrix_error(real + "0 1 1\n0 1 2\n"), "m.txt:3: entry (0, 1) occurs two times");
  EXPECT_EQ(matrix_error(real + "2 0 1\n"),
            "m.txt:2: entry (2, 0) is outside the matrix of 2 rows and 3 columns");
  EXPECT_EQ(matrix_error(real + "0 3 1\n"),
            "m.txt:2: entry (0, 3) is outside the matrix of 2 rows and 3 columns");
  EXPECT_EQ(matrix_error(real + "-1 0 1\n"),
            "m.txt:2: entry (-1, 0) is outside the matrix of 2 rows and 3 columns");
  EXPECT_EQ(matrix_error(real + "x 0 1\n"), "m.txt:2: row 'x' is not an integer");
  EXPECT_EQ(matrix_error(real + "0 1.0 1\n"), "m.txt:2: column '1.0' is not an integer");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 pattern 2 3\n0 1 1\n"),
            "m.txt:2: the entry has 3 fields, expected 2 for the kind 'pattern'");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 pattern 2 3\n0 1 .\n"),
            "m.txt:2: the entry has 3 fields, expected 2 for the kind 'pattern'");
  EXPECT_EQ(matrix_error(real + "0 1\n"),
            "m.txt:2: the entry has 2 fields, expected 3 for the kind 'real'");
  EXPECT_EQ(matrix_error(real + "0 1 nan\n"), "m.txt:2: value 'nan' is not a real number");
  EXPECT_EQ(matrix_error("sagmal-matrix 1 int 2 3\n0 1 1.5\n"),
            "m.txt:2: value '1.5' is not an integer");
  EXPECT_EQ(matrix_error(real + "0 1 .\n", KeptValues::refuse),
            "m.txt:2: the value '.' is valid only in an expected file or a result file");
  EXPECT_EQ(matrix_error(real + "0 1 1\x07\n"), "m.txt:2: unexpected byte 0x07");
  EXPECT_EQ(matrix_error(real + "0 1 1\r2\n1 1 1\n"), "m.txt:2: unexpected byte 0x0d");
}

// The writer writes the pairs that it gets, so that the full result of a
// wrong kernel shows them (15.6.5); the reader then refuses the file.
TEST(MatrixFile, WriterKeepsWrongPairs) {
  const MatrixData wrong{VectorKind::integer, 1, 2, {0, 3}, {5, 1, 1}, {1, 2, 3}, {}};
  const std::string text = write_matrix(wrong.view());
  EXPECT_EQ(text, "sagmal-matrix 1 int 1 2\n0 5 1\n0 1 2\n0 1 3\n");
  EXPECT_EQ(matrix_file_size(wrong.view()), text.size());
  EXPECT_EQ(matrix_error(text),
            "m.txt:2: entry (0, 5) is outside the matrix of 1 rows and 2 columns");
}

TEST(MatrixFile, WriterRefusesBadViews) {
  const auto refused = [](const MatrixData& m) {
    bool write_refused = false;
    bool size_refused = false;
    try {
      static_cast<void>(write_matrix(m.view()));
    } catch (const std::invalid_argument&) {
      write_refused = true;
    }
    try {
      static_cast<void>(matrix_file_size(m.view()));
    } catch (const std::invalid_argument&) {
      size_refused = true;
    }
    return write_refused && size_refused;
  };
  EXPECT_TRUE(refused({VectorKind::mask, 1, 1, {0, 1}, {0}, {1}, {}}));
  EXPECT_TRUE(refused({VectorKind::int_int, 1, 1, {0, 0}, {}, {}, {}}));
  EXPECT_TRUE(refused({VectorKind::real, -1, 1, {0}, {}, {}, {}}));
  EXPECT_TRUE(refused({VectorKind::real, 1, -1, {0, 0}, {}, {}, {}}));
  EXPECT_TRUE(refused({VectorKind::real, 2, 1, {0, 0}, {}, {}, {}}));        // row_ptr short
  EXPECT_TRUE(refused({VectorKind::real, 0, 0, {}, {}, {}, {}}));            // row_ptr empty
  EXPECT_TRUE(refused({VectorKind::real, 1, 1, {1, 1}, {0}, {1}, {}}));      // from 1
  EXPECT_TRUE(refused({VectorKind::real, 2, 1, {0, 1, 0}, {0}, {1}, {}}));   // decreases
  EXPECT_TRUE(refused({VectorKind::real, 1, 2, {0, 1}, {0, 1}, {1}, {}}));   // end
  EXPECT_TRUE(refused({VectorKind::real, 1, 1, {0, 1}, {0}, {}, {}}));       // no word
  EXPECT_TRUE(refused({VectorKind::real, 1, 1, {0, 1}, {0}, {1}, {0, 0}}));  // kept flags
  EXPECT_TRUE(refused({std::nullopt, 1, 1, {0, 1}, {0}, {1}, {}}));          // pattern words
  EXPECT_FALSE(refused({std::nullopt, 1, 1, {0, 1}, {0}, {}, {}}));
}

TEST(MatrixFile, StreamFailureIsIoError) {
  testing::FailingStreambuf buffer;
  buffer.fail_writes(true);
  std::ostream out(&buffer);
  const MatrixData m{VectorKind::integer, 1, 1, {0, 1}, {0}, {7}, {}};
  EXPECT_THROW(write_matrix_file(out, m.view(), "m.txt"), IoError);
}

// The exact size holds for the longest value texts too (15.6.5).
TEST(MatrixFile, SizeOfTheLongestValues) {
  const MatrixData m{
      VectorKind::real,
      1,
      2147483647,
      {0, 2},
      {0, 2147483646},
      {canonical_bits(-2.2250738585072014e-308), canonical_bits(-1.7976931348623157e308)},
      {}};
  const std::string text = write_matrix(m.view());
  EXPECT_EQ(matrix_file_size(m.view()), text.size());
  EXPECT_EQ(read_matrix(text).col_idx, m.col_idx);
}

// A random matrix of the kind: shape 0 has 0 rows, shape 1 has 0 columns,
// about one entry in four, and about one kept '.' in five values.
MatrixData random_matrix(Rng& rng, std::optional<VectorKind> kind, int shape) {
  MatrixData m;
  m.kind = kind;
  m.rows = shape == 0 ? 0 : static_cast<index_t>(1 + rng.below(20));
  m.cols = shape == 1 ? 0 : static_cast<index_t>(1 + rng.below(20));
  m.row_ptr.push_back(0);
  for (index_t i = 0; i < m.rows; ++i) {
    for (index_t j = 0; j < m.cols; ++j) {
      if (rng.below(4) == 0) {
        m.col_idx.push_back(j);
      }
    }
    m.row_ptr.push_back(static_cast<offset_t>(m.col_idx.size()));
  }
  if (kind.has_value()) {
    for (std::size_t k = 0; k < m.col_idx.size(); ++k) {
      const bool dot = rng.below(5) == 0;
      m.kept.push_back(dot ? 1 : 0);
      m.words.push_back(dot ? 0 : random_word(rng, *kind, 0));
    }
  }
  return m;
}

// Random files of each kind (rules/layer-1/test-discipline.md, "Randomized
// Tests"): sizes with 0 rows and 0 columns, random kept '.', read back equal,
// and the exact size.
TEST(MatrixFile, PropertyRoundTripEachKind) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (const std::optional<VectorKind> kind :
         {std::optional<VectorKind>(VectorKind::real),
          std::optional<VectorKind>(VectorKind::integer), std::optional<VectorKind>()}) {
      for (int shape = 0; shape < 3; ++shape) {
        const MatrixData m = random_matrix(rng, kind, shape);
        const std::string text = write_matrix(m.view());
        EXPECT_EQ(matrix_file_size(m.view()), text.size());
        const MatrixFile file = read_matrix(text);
        EXPECT_EQ(file.kind, m.kind);
        EXPECT_EQ(file.rows, m.rows);
        EXPECT_EQ(file.cols, m.cols);
        EXPECT_EQ(file.row_ptr, m.row_ptr) << text;
        EXPECT_EQ(file.col_idx, m.col_idx);
        EXPECT_EQ(file.words, m.words);
        EXPECT_EQ(file.kept, m.kept);
        EXPECT_EQ(write_matrix(file.view()), text);
      }
    }
  }
}

}  // namespace
}  // namespace sagmal
