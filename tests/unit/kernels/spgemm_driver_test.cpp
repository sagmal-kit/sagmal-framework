// The typed driver of K2 (docs/architecture.md, 15.2.4, 15.2.5, 15.3.5,
// 15.3.6, 15.5 and 15.6.5) with the public skeleton and test kernels that
// calculate no product (ADR-008, point 1; DC-F2): each returns nothing, a
// stored result or an invented result. The main of the program starts
// Kokkos.

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/kernels/internal/kernel_inputs.hpp"
#include "sagmal/kernels/internal/value_words.hpp"
#include "sagmal/kernels/spgemm.hpp"
#include "spgemm.hpp"  // skeletons/spgemm.hpp: MySpgemm
#include "support/fake_clock.hpp"
#include "support/fake_result_files.hpp"
#include "support/memory_opener.hpp"
#include "support/optional_value.hpp"
#include "support/spgemm_fixed.hpp"

namespace sagmal::spgemm {
namespace {

using testing::FixedSpgemm;

// --- Test kernels: no product (ADR-008, point 1) ----------------------------

// The small input row2 (below): C = A (x) B has the row 0 with (0, 0) = 5 and
// (0, 2) = 3 for plus-times. The kernels return this stored result, or a
// broken form of it, with the columns in the given order.
template <class S>
CsrResult<typename S::value_type> row2_result(std::vector<offset_t> row_ptr,
                                              std::vector<index_t> columns) {
  using V = typename S::value_type;
  std::vector<V> values;
  values.reserve(columns.size());
  for (const index_t column : columns) {
    values.push_back(column == 0 ? V{5} : V{3});
  }
  return {1, 3, std::move(row_ptr), std::move(columns), std::move(values)};
}

// The masked function of the variants below that run only without a mask.
struct OnlyWithoutMask {
  static constexpr Forms forms = seq_only;
  template <Semiring S>
  static void seq_masked(CsrView<typename S::a_type> /*A*/, CsrView<typename S::x_type> /*B*/,
                         CsrView<pattern_t> /*M*/, std::span<typename S::value_type> /*c*/) {
    const KernelTimer timer;
  }
};

// The columns of the row in another order: valid (10.5), so ok.
struct Unsorted : OnlyWithoutMask {
  static constexpr std::string_view variant = "unsorted";
  template <Semiring S>
  static CsrResult<typename S::value_type> seq(CsrView<typename S::a_type> /*A*/,
                                               CsrView<typename S::x_type> /*B*/) {
    const KernelTimer timer;
    return row2_result<S>({0, 2}, {2, 0});
  }
};

// The column 2 two times, not next to each other: K2.2 b.
struct Duplicate : OnlyWithoutMask {
  static constexpr std::string_view variant = "duplicate";
  template <Semiring S>
  static CsrResult<typename S::value_type> seq(CsrView<typename S::a_type> /*A*/,
                                               CsrView<typename S::x_type> /*B*/) {
    const KernelTimer timer;
    return row2_result<S>({0, 3}, {2, 0, 2});
  }
};

// row_ptr ends with 3, but the arrays have 2 entries: K2.1 e.
struct BrokenRowPtr : OnlyWithoutMask {
  static constexpr std::string_view variant = "broken";
  template <Semiring S>
  static CsrResult<typename S::value_type> seq(CsrView<typename S::a_type> /*A*/,
                                               CsrView<typename S::x_type> /*B*/) {
    const KernelTimer timer;
    return row2_result<S>({0, 3}, {2, 0});
  }
};

// The stored result of row2, but no timer line in any function: T.
struct NoTimer {
  static constexpr std::string_view variant = "no-timer";
  static constexpr Forms forms = seq_and_kokkos;
  template <Semiring S>
  static CsrResult<typename S::value_type> seq(CsrView<typename S::a_type> /*A*/,
                                               CsrView<typename S::x_type> /*B*/) {
    return row2_result<S>({0, 2}, {2, 0});
  }
  template <Semiring S>
  static void seq_masked(CsrView<typename S::a_type> /*A*/, CsrView<typename S::x_type> /*B*/,
                         CsrView<pattern_t> /*M*/, std::span<typename S::value_type> /*c*/) {}
  template <Semiring S, class Space>
  static void kokkos_masked(const Space& /*exec*/, DeviceCsr<typename S::a_type, Space> /*A*/,
                            DeviceCsr<typename S::x_type, Space> /*B*/,
                            DeviceCsr<pattern_t, Space> /*M*/,
                            Kokkos::View<typename S::value_type*, Space> /*c*/) {}
};

// Throws after the timer line.
struct Throws {
  static constexpr std::string_view variant = "throws";
  static constexpr Forms forms = seq_only;
  template <Semiring S>
  static CsrResult<typename S::value_type> seq(CsrView<typename S::a_type> /*A*/,
                                               CsrView<typename S::x_type> /*B*/) {
    const KernelTimer timer;
    throw std::runtime_error("the kernel gave up");
  }
  template <Semiring S>
  static void seq_masked(CsrView<typename S::a_type> /*A*/, CsrView<typename S::x_type> /*B*/,
                         CsrView<pattern_t> /*M*/, std::span<typename S::value_type> /*c*/) {
    const KernelTimer timer;
    throw std::runtime_error("the kernel gave up");
  }
};

// An invented result on the graph of OneGraph, not a product: the value 1 for
// each mask entry, and the row {(0, 0), (0, 1), (0, 2)} with the value 2
// without a mask.
struct Invented {
  static constexpr std::string_view variant = "invented";
  static constexpr Forms forms = seq_and_kokkos;
  template <Semiring S>
  static CsrResult<typename S::value_type> seq(CsrView<typename S::a_type> /*A*/,
                                               CsrView<typename S::x_type> /*B*/) {
    const KernelTimer timer;
    using V = typename S::value_type;
    return {1, 3, {0, 3}, {0, 1, 2}, {V{2}, V{2}, V{2}}};
  }
  template <Semiring S>
  static void seq_masked(CsrView<typename S::a_type> /*A*/, CsrView<typename S::x_type> /*B*/,
                         CsrView<pattern_t> /*M*/, std::span<typename S::value_type> c) {
    const KernelTimer timer;
    std::fill(c.begin(), c.end(), typename S::value_type{1});
  }
  template <Semiring S, class Space>
  static void kokkos_masked(const Space& exec, DeviceCsr<typename S::a_type, Space> /*A*/,
                            DeviceCsr<typename S::x_type, Space> /*B*/,
                            DeviceCsr<pattern_t, Space> /*M*/,
                            Kokkos::View<typename S::value_type*, Space> c) {
    const DeviceKernelTimer<Space> timer(exec);
    Kokkos::deep_copy(exec, c, typename S::value_type{1});
  }
};

// What SharedInputs saw in its last call: which arrays of A, B and M are the
// same device arrays (15.5.3).
struct SharedRecord {
  int calls = 0;
  bool b_is_a = false;
  bool mask_is_a = false;
  bool values_shared = false;  // A and B with values: the same values array
};

SharedRecord& shared_record() {
  static SharedRecord record;
  return record;
}

// Records the device arrays and writes nothing (the sentinel stays).
struct SharedInputs {
  static constexpr std::string_view variant = "shared";
  static constexpr Forms forms = kokkos_only;
  template <Semiring S, class Space>
  static void kokkos_masked(const Space& exec, DeviceCsr<typename S::a_type, Space> A,
                            DeviceCsr<typename S::x_type, Space> B, DeviceCsr<pattern_t, Space> M,
                            Kokkos::View<typename S::value_type*, Space> /*c*/) {
    const DeviceKernelTimer<Space> timer(exec);
    SharedRecord& record = shared_record();
    ++record.calls;
    record.b_is_a = A.row_ptr.data() == B.row_ptr.data() && A.col_idx.data() == B.col_idx.data();
    record.mask_is_a = A.row_ptr.data() == M.row_ptr.data() && A.col_idx.data() == M.col_idx.data();
    if constexpr (!std::is_same_v<typename S::a_type, pattern_t> &&
                  !std::is_same_v<typename S::x_type, pattern_t>) {
      record.values_shared = A.values.data() == B.values.data();
    } else {
      record.values_shared = false;
    }
  }
};

// The skeleton with only the sequential form.
struct SeqOnly : MySpgemm {
  static constexpr std::string_view variant = "seq-only";
  static constexpr Forms forms = seq_only;
};

// --- Fakes ---------------------------------------------------------------------

class FakeSink final : public RunSink {
 public:
  void identity(const InputIdentity& id, std::optional<int> /*threads*/,
                std::string_view /*device*/) override {
    events.push_back("identity " + id.graph.name);
  }
  void begin(std::size_t run) override { events.push_back("begin " + std::to_string(run)); }
  void row(std::size_t run, std::span<const CsvField> fields) override {
    runs.push_back(run);
    rows.emplace_back(fields.begin(), fields.end());
  }
  void warning(std::string_view message) override { warnings.emplace_back(message); }
  void error(std::string_view message) override { errors.emplace_back(message); }
  void stop(StopKind /*kind*/, std::string_view message) override {
    events.push_back("stop " + std::string(message));
  }
  void end() override { events.emplace_back("end"); }

  std::vector<std::string> events;
  std::vector<std::string> warnings;
  std::vector<std::string> errors;
  std::vector<std::vector<CsvField>> rows;
  std::vector<std::size_t> runs;  // the run index of each row
};

// The triangle 0-1-2 with the weight 2 on each entry (symmetric), or the
// directed cycle 0 -> 1 -> 2 -> 0.
class OneGraph final : public GraphReader {
 public:
  [[nodiscard]] LoadedGraph read(const GraphRequest& request) const override {
    last = request;
    LoadedGraph loaded;
    if (directed) {
      CsrMatrix<pattern_t> structure(3, 3, {0, 1, 2, 3}, {1, 2, 0});
      loaded.graph = Graph(std::move(structure), {2.0, 2.0, 2.0});
    } else {
      CsrMatrix<pattern_t> structure(3, 3, {0, 2, 4, 6}, {1, 2, 0, 2, 0, 1});
      loaded.graph = Graph(std::move(structure), std::vector<weight_t>(6, 2.0));
    }
    loaded.identity = GraphIdentity{"g.mtx", SourceKind::file, "", 0xabcU};
    return loaded;
  }
  bool directed = false;
  mutable std::optional<GraphRequest> last;
};

class FakeReferences final : public ReferenceDataReader {
 public:
  [[nodiscard]] ReferenceData read(const std::filesystem::path& file,
                                   std::uint64_t hash) const override {
    asked.push_back(file.string());
    if (!data.has_value()) {
      throw IoError(file.filename().string(), "cannot open the file");
    }
    EXPECT_EQ(hash, 0xabcU);
    return *data;
  }
  [[nodiscard]] std::optional<ReferenceData> read_if_exists(const std::filesystem::path& file,
                                                            std::uint64_t hash) const override {
    asked.push_back(file.string());
    EXPECT_EQ(hash, 0xabcU);
    return data;
  }
  std::optional<ReferenceData> data;
  mutable std::vector<std::string> asked;
};

// --- Small cases with fixed data (15.6.2, 15.6.3) ---------------------------

const std::filesystem::path cases_dir = "cases";
const std::filesystem::path folder = "cases/spgemm";

// The random mask of a 5 x 5 grid for seed 1 (15.6.1): the Python model of
// 13.15 gives these positions.
const std::vector<std::pair<index_t, index_t>> random_5x5{{0, 1}, {0, 4}, {1, 2}, {1, 3}, {1, 4},
                                                          {2, 1}, {2, 2}, {2, 4}, {3, 1}, {3, 4},
                                                          {4, 0}, {4, 1}, {4, 3}, {4, 4}};

// The lines of a matrix file: one entry for each position of random_5x5,
// with `value` at (1, 2) and `zero` elsewhere; no value for a pattern.
std::string random_5x5_file(std::string_view kind, std::string_view value, std::string_view zero) {
  std::string text = "sagmal-matrix 1 " + std::string(kind) + " 5 5\n";
  for (const auto& [i, j] : random_5x5) {
    text += std::to_string(i) + " " + std::to_string(j);
    if (kind != "pattern") {
      text += " " + std::string(i == 1 && j == 2 ? value : zero);
    }
    text += "\n";
  }
  return text;
}

void add_small_cases(testing::MemoryOpener& files) {
  const std::string oe = "one-entry/one-entry.mtx one-entry/one-entry-b.mtx ";
  files.add_file(folder / "cases.txt",
                 "sagmal-cases 1\npart spgemm\nseed 1\n"
                 "one-entry/plus-times/none plus-times none " +
                     oe + "- one-entry/plus-times/none.expected.txt -\n" +
                     "one-entry/plus-times/random plus-times random " + oe +
                     "one-entry/mask-random.txt one-entry/plus-times/random.expected.txt 1\n" +
                     "one-entry/plus-pair/random plus-pair random " + oe +
                     "one-entry/mask-random.txt one-entry/plus-pair/random.expected.txt 1\n" +
                     "one-entry/plus-times/zeros plus-times zeros " + oe +
                     "one-entry/mask-zeros.txt one-entry/plus-times/zeros.expected.txt 0\n" +
                     "row2/plus-times/none plus-times none row2/row2.mtx row2/row2-b.mtx - "
                     "row2/plus-times/none.expected.txt -\n");
  // one-entry: A(1, 3) = 6 and B(3, 2) = 7 (tests/support/spgemm_fixed.hpp).
  files.add_file(folder / "one-entry/one-entry.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n5 5 1\n2 4 6\n");
  files.add_file(folder / "one-entry/one-entry-b.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n5 5 1\n4 3 7\n");
  files.add_file(folder / "one-entry/mask-random.txt", random_5x5_file("pattern", "", ""));
  files.add_file(folder / "one-entry/mask-zeros.txt", "sagmal-matrix 1 pattern 5 5\n");
  files.add_file(folder / "one-entry/plus-times/none.expected.txt",
                 "sagmal-matrix 1 real 5 5\n1 2 42\n");
  files.add_file(folder / "one-entry/plus-times/random.expected.txt",
                 random_5x5_file("real", "42", "0"));
  files.add_file(folder / "one-entry/plus-pair/random.expected.txt",
                 random_5x5_file("int", "1", "0"));
  files.add_file(folder / "one-entry/plus-times/zeros.expected.txt", "sagmal-matrix 1 real 5 5\n");
  // row2: A is 1 x 2 with (0, 0) = 1, (0, 1) = 1; B is 2 x 3 with (0, 2) = 3,
  // (1, 0) = 5. Thus C(0, 0) = 5 and C(0, 2) = 3 for plus-times.
  files.add_file(folder / "row2/row2.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n1 2 2\n1 1 1\n1 2 1\n");
  files.add_file(folder / "row2/row2-b.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n2 3 2\n1 3 3\n2 1 5\n");
  files.add_file(folder / "row2/plus-times/none.expected.txt",
                 "sagmal-matrix 1 real 1 3\n0 0 5\n0 2 3\n");
}

struct Fixture {
  explicit Fixture(Mode mode) {
    row.mode = mode;
    options.repetitions = 1;
    add_small_cases(files);
  }

  RunOptions options;
  OneGraph graphs;
  FakeReferences references;
  testing::MemoryOpener files;
  testing::FakeClock clock;
  std::ostringstream err;
  Log log{err};
  FakeSink sink;
  RowContext row{build_info(), "spgemm", "main", Mode::seq,    default_backend(),
                 std::nullopt, "",       "cpu",  std::nullopt, 1};
  testing::FakeResultFiles result_files;
  std::optional<KokkosSession> session;

  WorkerContext context() {
    return WorkerContext{options, part_info(), row.variant, graphs,       references, files,  clock,
                         log,     sink,        row,         result_files, cases_dir,  session};
  }

  [[nodiscard]] std::string field(std::size_t r, std::string_view column) const {
    const auto columns = csv_columns(part_info());
    const auto at = std::find(columns.begin(), columns.end(), column);
    if (at == columns.end()) {
      throw std::logic_error("no column " + std::string(column));
    }
    const CsvField& value = sink.rows.at(r).at(static_cast<std::size_t>(at - columns.begin()));
    // The text itself, without the quotes of the CSV form.
    if (value.kind == CsvField::Kind::text) {
      return value.text;
    }
    return format_csv_field(value);
  }

  // The keys of the rows, from p_semiring and p_mask.
  [[nodiscard]] std::vector<std::string> keys() const {
    std::vector<std::string> keys;
    for (std::size_t r = 0; r < sink.rows.size(); ++r) {
      keys.push_back(field(r, "p_semiring") + "/" + field(r, "p_mask"));
    }
    return keys;
  }
};

// The reference data of OneGraph (seed 1) with the K2 input rule.
ReferenceData graph_reference() {
  ReferenceData data(0xabc, 1);
  data.add_integer(part_name, kernels::input_rule_key, input_rule);
  return data;
}

// --- Small cases: the skeleton and the variant fixed --------------------------

TEST(SpgemmDriver, SkeletonSeqOnSmallCases) {
  Fixture f(Mode::seq);
  WorkerContext context = f.context();
  run_spgemm<MySpgemm>(context);
  ASSERT_FALSE(f.sink.events.empty());
  EXPECT_EQ(f.sink.events.front(), "identity small");
  ASSERT_EQ(f.sink.rows.size(), 5U);  // the seq plan has each case (15.3.5)
  // Without a mask: the empty CsrResult fails K2.1.
  EXPECT_EQ(f.field(0, "status"), "fail");
  EXPECT_EQ(f.field(0, "failure"), "wrong_result");
  EXPECT_EQ(f.field(0, "message"),
            "K2.1: the result has 0 rows and 0 columns; expected 5 rows and 5 columns");
  // With a mask: the sentinel of 15.2.5 stays and fails K2.3.
  EXPECT_EQ(f.field(1, "message"),
            "K2.3: case one-entry/plus-times/random, row 0, column 1: expected 0, calculated 0.5");
  EXPECT_EQ(f.field(2, "message"),
            "K2.3: case one-entry/plus-pair/random, row 0, column 1: expected 0, calculated "
            "-9223372036854775808");
  // A mask without an entry: the skeleton passes (15.2.6).
  EXPECT_EQ(f.field(3, "status"), "ok") << f.field(3, "message");
  EXPECT_EQ(f.field(4, "status"), "fail");
  // The graph columns of a small case: its A (15.6.4).
  EXPECT_EQ(f.field(1, "graph"), "one-entry.mtx");
  EXPECT_EQ(f.field(1, "graph_source"), "file");
  EXPECT_FALSE(f.field(1, "graph_hash").empty());
  EXPECT_EQ(f.field(1, "vertices"), "5");
  EXPECT_EQ(f.field(1, "entries"), "1");
  EXPECT_EQ(f.field(1, "seed"), "1");
  EXPECT_EQ(f.field(1, "p_input"), "small");
  EXPECT_EQ(f.field(4, "graph"), "row2.mtx");
  EXPECT_NE(f.field(1, "graph_hash"), f.field(4, "graph_hash"));
  // No counter and no phase (15.3.6); the q_ columns only for an ok row.
  EXPECT_EQ(f.field(1, "kernel_time_s"), "");
  EXPECT_EQ(f.field(1, "extra"), "");
  EXPECT_EQ(f.field(1, "q_products"), "");
  EXPECT_EQ(f.field(3, "q_products"), "0");
  EXPECT_EQ(f.field(3, "q_result_entries"), "0");
  EXPECT_FALSE(f.field(1, "time_s").empty());
  EXPECT_EQ(f.field(1, "transfer_in_s"), "");
}

TEST(SpgemmDriver, SkeletonKokkosRunsOnlyTheMaskedSmallCases) {
  Fixture f(Mode::kokkos);
  WorkerContext context = f.context();
  run_spgemm<MySpgemm>(context);
  ASSERT_EQ(f.sink.rows.size(), 3U);
  EXPECT_EQ(f.keys(), (std::vector<std::string>{"plus-times/random", "plus-pair/random",
                                                "plus-times/zeros"}));
  EXPECT_EQ(f.field(0, "message"),
            "K2.3: case one-entry/plus-times/random, row 0, column 1: expected 0, calculated 0.5");
  EXPECT_EQ(f.field(2, "status"), "ok");
  EXPECT_FALSE(f.field(0, "transfer_in_s").empty());
  EXPECT_FALSE(f.field(0, "transfer_out_s").empty());
}

TEST(SpgemmDriver, FixedGetsOkOnOneEntryInEachForm) {
  for (const Mode mode : {Mode::seq, Mode::kokkos}) {
    Fixture f(mode);
    f.options.case_key = "one-entry";
    WorkerContext context = f.context();
    run_spgemm<FixedSpgemm>(context);
    ASSERT_EQ(f.sink.rows.size(), mode == Mode::seq ? 4U : 3U);
    for (std::size_t r = 0; r < f.sink.rows.size(); ++r) {
      EXPECT_EQ(f.field(r, "status"), "ok") << f.field(r, "message");
    }
    if (mode == Mode::seq) {
      // Without a mask: the products of A times B (the row 3 of B has one
      // entry) and the entries of C.
      EXPECT_EQ(f.field(0, "q_products"), "1");
      EXPECT_EQ(f.field(0, "q_result_entries"), "1");
    }
    // With a mask: the products of the index line and nnz(M).
    const std::size_t masked = mode == Mode::seq ? 1 : 0;
    EXPECT_EQ(f.field(masked, "q_products"), "1");
    EXPECT_EQ(f.field(masked, "q_result_entries"), "14");
  }
}

TEST(SpgemmDriver, NoTimerLineFailsT) {
  Fixture f(Mode::seq);
  f.options.case_key = "one-entry/plus-times/zeros";
  WorkerContext context = f.context();
  run_spgemm<NoTimer>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "fail");
  EXPECT_EQ(f.field(0, "message"),
            "timer line: 0 kernel calls; the first line of each kernel function must be the "
            "timer line");
}

TEST(SpgemmDriver, ThrowingKernelGivesException) {
  Fixture f(Mode::seq);
  f.options.repetitions = 2;
  f.options.case_key = "one-entry/plus-times";
  WorkerContext context = f.context();
  run_spgemm<Throws>(context);
  ASSERT_EQ(f.sink.rows.size(), 6U);
  for (std::size_t r = 0; r < 6; ++r) {
    EXPECT_EQ(f.field(r, "status"), "fail");
    EXPECT_EQ(f.field(r, "failure"), "exception");
    EXPECT_EQ(f.field(r, "message"), "the kernel gave up");
    EXPECT_EQ(f.field(r, "time_s"), "");
    EXPECT_EQ(f.field(r, "q_products"), "");
  }
  EXPECT_EQ(f.field(5, "repetition"), "1");
}

TEST(SpgemmDriver, ColumnsInAnyOrderAreOk) {
  Fixture f(Mode::seq);
  f.options.case_key = "row2";
  WorkerContext context = f.context();
  run_spgemm<Unsorted>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "ok") << f.field(0, "message");
  EXPECT_EQ(f.field(0, "q_products"), "2");
  EXPECT_EQ(f.field(0, "q_result_entries"), "2");
}

TEST(SpgemmDriver, ColumnTwoTimesFailsK22) {
  Fixture f(Mode::seq);
  f.options.case_key = "row2";
  WorkerContext context = f.context();
  run_spgemm<Duplicate>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "failure"), "wrong_result");
  EXPECT_EQ(f.field(0, "message"), "K2.2: row 0 has the column 2 two times");
}

TEST(SpgemmDriver, BrokenRowPtrFailsK21) {
  Fixture f(Mode::seq);
  f.options.case_key = "row2";
  WorkerContext context = f.context();
  run_spgemm<BrokenRowPtr>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "failure"), "wrong_result");
  EXPECT_EQ(f.field(0, "message"),
            "K2.1: row_ptr ends with 3; col_idx has 2 entries and values has 2");
}

TEST(SpgemmDriver, FormNotStatedGivesSkip) {
  Fixture f(Mode::kokkos);
  WorkerContext context = f.context();
  run_spgemm<SeqOnly>(context);
  ASSERT_EQ(f.sink.rows.size(), 3U);
  EXPECT_EQ(f.field(0, "status"), "skip");
  EXPECT_EQ(f.field(0, "message"), "the variant does not supply the Kokkos form");
  EXPECT_EQ(f.field(0, "graph"), "one-entry.mtx");
}

TEST(SpgemmDriver, MissingCaseFolderIsAnInputError) {
  Fixture f(Mode::seq);
  f.files = testing::MemoryOpener();
  WorkerContext context = f.context();
  EXPECT_THROW(run_spgemm<MySpgemm>(context), InputError);
  EXPECT_TRUE(f.sink.rows.empty());
  EXPECT_TRUE(f.sink.events.empty());
}

// --- The full result (15.6.5) --------------------------------------------------

TEST(SpgemmDriver, KeptSentinelShowsADot) {
  Fixture f(Mode::seq);
  f.options.case_key = "one-entry/plus-times/random";
  f.options.result_dir = std::filesystem::path("out");
  WorkerContext context = f.context();
  run_spgemm<MySpgemm>(context);
  const std::string name = "spgemm.main.seq.small.one-entry.plus-times.random.txt";
  ASSERT_EQ(f.result_files.files.count(name), 1U);
  const std::string text = f.result_files.files[name];
  EXPECT_EQ(text.substr(0, text.find('\n')), "sagmal-matrix 1 real 5 5");
  EXPECT_NE(text.find("\n1 2 .\n"), std::string::npos) << text;
  EXPECT_EQ(text.find(" 0.5"), std::string::npos) << text;
}

TEST(SpgemmDriver, CorrectResultFileEqualsTheExpectedFile) {
  for (const Mode mode : {Mode::seq, Mode::kokkos}) {
    Fixture f(mode);
    f.options.case_key = "one-entry/plus-pair";
    f.options.result_dir = std::filesystem::path("out");
    WorkerContext context = f.context();
    run_spgemm<FixedSpgemm>(context);
    const std::string form =
        mode == Mode::seq ? "seq" : "kokkos-" + std::string(backend_name(default_backend()));
    const std::string name = "spgemm.main." + form + ".small.one-entry.plus-pair.random.txt";
    ASSERT_EQ(f.result_files.files.count(name), 1U);
    EXPECT_EQ(f.result_files.files[name], random_5x5_file("int", "1", "0"));
  }
}

TEST(SpgemmDriver, ResultFileWithoutAMaskHasTheSortedRows) {
  Fixture f(Mode::seq);
  f.options.case_key = "row2";
  f.options.result_dir = std::filesystem::path("out");
  WorkerContext context = f.context();
  run_spgemm<Unsorted>(context);
  EXPECT_EQ(f.result_files.files["spgemm.main.seq.small.row2.plus-times.none.txt"],
            "sagmal-matrix 1 real 1 3\n0 0 5\n0 2 3\n");
  EXPECT_TRUE(f.sink.warnings.empty());
}

TEST(SpgemmDriver, ResultFileKeepsAColumnTwoTimes) {
  Fixture f(Mode::seq);
  f.options.case_key = "row2";
  f.options.result_dir = std::filesystem::path("out");
  WorkerContext context = f.context();
  run_spgemm<Duplicate>(context);
  EXPECT_EQ(f.result_files.files["spgemm.main.seq.small.row2.plus-times.none.txt"],
            "sagmal-matrix 1 real 1 3\n0 0 5\n0 2 3\n0 2 3\n");
}

TEST(SpgemmDriver, ResultThatFailsK21GetsNoFileAndOneWarning) {
  Fixture f(Mode::seq);
  f.options.case_key = "row2";
  f.options.repetitions = 3;
  f.options.result_dir = std::filesystem::path("out");
  WorkerContext context = f.context();
  run_spgemm<BrokenRowPtr>(context);
  ASSERT_EQ(f.sink.rows.size(), 3U);
  EXPECT_TRUE(f.result_files.parts.empty());
  EXPECT_TRUE(f.result_files.files.empty());
  EXPECT_EQ(f.sink.warnings, (std::vector<std::string>{
                                 "no result file for case row2/plus-times/none: the result fails "
                                 "K2.1"}));
}

TEST(SpgemmDriver, ResultFileAfterATFailure) {
  Fixture f(Mode::seq);
  f.options.case_key = "row2";
  f.options.result_dir = std::filesystem::path("out");
  WorkerContext context = f.context();
  run_spgemm<NoTimer>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "fail");
  EXPECT_EQ(f.result_files.files["spgemm.main.seq.small.row2.plus-times.none.txt"],
            "sagmal-matrix 1 real 1 3\n0 0 5\n0 2 3\n");
}

// --- A graph (15.3) -----------------------------------------------------------------

TEST(SpgemmDriver, GraphWithoutReferenceDataGivesSkip) {
  Fixture f(Mode::seq);
  f.options.graph = std::filesystem::path("data/g.mtx");
  f.options.seed = 4;
  f.row.seed = 4;
  WorkerContext context = f.context();
  run_spgemm<Invented>(context);
  const auto& request = testing::value_of(f.graphs.last);
  EXPECT_EQ(request.direction, Direction::as_stored);
  EXPECT_EQ(request.weights, Weights::file_or_seed);
  EXPECT_EQ(request.seed, 4U);
  EXPECT_EQ(f.references.asked, (std::vector<std::string>{"data/g.ref"}));
  EXPECT_EQ(f.sink.events.front(), "identity g.mtx");
  // The four cases in the order of 11.4 (15.3.2).
  EXPECT_EQ(f.keys(), (std::vector<std::string>{"plus-times/a", "plus-pair/a", "plus-second/none",
                                                "plus-pair/none"}));
  for (std::size_t r = 0; r < 4; ++r) {
    EXPECT_EQ(f.field(r, "status"), "skip") << r << " " << f.field(r, "message");
    EXPECT_EQ(f.field(r, "message"), "no reference data for this graph");
    EXPECT_EQ(f.field(r, "graph"), "g.mtx");
    EXPECT_EQ(f.field(r, "graph_hash"), "0000000000000abc");
    EXPECT_EQ(f.field(r, "vertices"), "3");
    EXPECT_EQ(f.field(r, "entries"), "6");
    EXPECT_EQ(f.field(r, "p_input"), "graph");
    EXPECT_EQ(f.field(r, "seed"), "4");
    EXPECT_EQ(f.field(r, "q_products"), "");
  }
}

// An ok row on a graph: the invented results and fingerprints made from them.
// q_products: the masked count on a symmetric graph (6 x the triangles), and
// m without a mask (15.3.6).
TEST(SpgemmDriver, GraphRowsGetTheProducts) {
  Fixture f(Mode::seq);
  f.options.graph = std::filesystem::path("g.mtx");
  f.options.case_key = "plus-pair";
  ReferenceData data = graph_reference();
  const Graph graph = f.graphs.read(kernels::graph_request(*f.options.graph, 1)).graph;
  const std::vector<std::uint64_t> ones(6, 1);
  data.add_fingerprint(part_name, "plus-pair/a", masked_fingerprint(graph.pattern(), ones));
  const CsrWords row{1, 3, {0, 3}, {0, 1, 2}, {2, 2, 2}};
  data.add_fingerprint(part_name, "plus-pair/none", csr_fingerprint(row));
  f.references.data = data;
  WorkerContext context = f.context();
  run_spgemm<Invented>(context);
  ASSERT_EQ(f.sink.rows.size(), 2U);
  EXPECT_EQ(f.keys(), (std::vector<std::string>{"plus-pair/a", "plus-pair/none"}));
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_EQ(f.field(r, "status"), "ok") << f.field(r, "message");
    EXPECT_EQ(f.field(r, "q_products"), "6");
  }
  EXPECT_EQ(f.field(0, "q_result_entries"), "6");
  EXPECT_EQ(f.field(1, "q_result_entries"), "3");
}

TEST(SpgemmDriver, StoredMaskedProductsWinOverTheCount) {
  Fixture f(Mode::kokkos);
  f.options.graph = std::filesystem::path("g.mtx");
  f.options.case_key = "plus-pair/a";
  ReferenceData data = graph_reference();
  data.add_integer(part_name, masked_products_key, 99);
  const Graph graph = f.graphs.read(kernels::graph_request(*f.options.graph, 1)).graph;
  data.add_fingerprint(part_name, "plus-pair/a",
                       masked_fingerprint(graph.pattern(), std::vector<std::uint64_t>(6, 1)));
  f.references.data = data;
  WorkerContext context = f.context();
  run_spgemm<Invented>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "ok") << f.field(0, "message");
  EXPECT_EQ(f.field(0, "q_products"), "99");
}

TEST(SpgemmDriver, DirectedGraphWithoutTheRecordHasNoMaskedProducts) {
  Fixture f(Mode::seq);
  f.graphs.directed = true;
  f.options.graph = std::filesystem::path("g.mtx");
  f.options.case_key = "plus-pair/a";
  ReferenceData data = graph_reference();
  const Graph graph = f.graphs.read(kernels::graph_request(*f.options.graph, 1)).graph;
  data.add_fingerprint(part_name, "plus-pair/a",
                       masked_fingerprint(graph.pattern(), std::vector<std::uint64_t>(3, 1)));
  f.references.data = data;
  WorkerContext context = f.context();
  run_spgemm<Invented>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "ok") << f.field(0, "message");
  EXPECT_EQ(f.field(0, "q_products"), "");
  EXPECT_EQ(f.field(0, "q_result_entries"), "3");
}

TEST(SpgemmDriver, GraphFingerprintNamesTheBlock) {
  Fixture f(Mode::kokkos);
  f.options.graph = std::filesystem::path("g.mtx");
  f.options.reference = std::filesystem::path("other.ref");
  f.options.case_key = "plus-times/a";
  ReferenceData data = graph_reference();
  const Graph graph = f.graphs.read(kernels::graph_request(*f.options.graph, 1)).graph;
  // Invented words: the skeleton keeps the sentinel in each entry.
  const Fingerprint expected =
      masked_fingerprint(graph.pattern(), std::vector<std::uint64_t>(6, canonical_bits(4.0)));
  data.add_fingerprint(part_name, "plus-times/a", expected);
  f.references.data = data;
  WorkerContext context = f.context();
  run_spgemm<MySpgemm>(context);
  EXPECT_EQ(f.references.asked, (std::vector<std::string>{"other.ref"}));
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "fail");
  const std::string prefix =
      "K2.3: case plus-times/a, block 21 (rows 0 to 0): expected block hash " +
      text::format_hex16(expected.blocks[21]) + ", calculated ";
  EXPECT_EQ(f.field(0, "message").rfind(prefix, 0), 0U) << f.field(0, "message");
  EXPECT_NE(f.field(0, "message").find("; seed 1"), std::string::npos);
}

TEST(SpgemmDriver, GeneratorWithoutReferenceAsksNoFile) {
  Fixture f(Mode::seq);
  f.options.graph = GeneratorSpec{};
  f.options.case_key = "plus-times/a";
  WorkerContext context = f.context();
  run_spgemm<MySpgemm>(context);
  EXPECT_TRUE(f.references.asked.empty());
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "skip");
}

TEST(SpgemmDriver, MissingReferenceFileIsAnIoError) {
  Fixture f(Mode::seq);
  f.options.graph = std::filesystem::path("g.mtx");
  f.options.reference = std::filesystem::path("none.ref");
  WorkerContext context = f.context();
  EXPECT_THROW(run_spgemm<MySpgemm>(context), IoError);
  EXPECT_TRUE(f.sink.rows.empty());
}

// --- Device copies (15.5.3; DC9.1-7) ------------------------------------------------

TEST(SpgemmDriver, OneDeviceCopyOnAGraph) {
  Fixture f(Mode::kokkos);
  f.options.graph = std::filesystem::path("g.mtx");
  for (const std::string_view key : {"plus-times/a", "plus-pair/a"}) {
    f.options.case_key = std::string(key);
    shared_record() = SharedRecord{};
    WorkerContext context = f.context();
    run_spgemm<SharedInputs>(context);
    EXPECT_EQ(shared_record().calls, 1) << key;
    EXPECT_TRUE(shared_record().b_is_a) << key;
    EXPECT_TRUE(shared_record().mask_is_a) << key;
    // Case 1 reads the values of A and B: one copy with its values.
    EXPECT_EQ(shared_record().values_shared, key == "plus-times/a") << key;
  }
}

TEST(SpgemmDriver, SmallCaseWithAnotherBCopiesEachMatrix) {
  Fixture f(Mode::kokkos);
  f.options.case_key = "one-entry/plus-times/random";
  shared_record() = SharedRecord{};
  WorkerContext context = f.context();
  run_spgemm<SharedInputs>(context);
  EXPECT_EQ(shared_record().calls, 1);
  EXPECT_FALSE(shared_record().b_is_a);
  EXPECT_FALSE(shared_record().mask_is_a);
  EXPECT_FALSE(shared_record().values_shared);
}

// --- The plan of each form and the group of a graph (15.3.5; DC9.1-2, DC9.1-15) ---

struct GroupCase {
  std::string path;
  Mode mode;
  std::vector<std::string> keys;
};

TEST(SpgemmDriver, PlanOfEachFormFollowsTheGroupOfTheGraph) {
  const std::vector<std::string> all{"plus-times/a", "plus-pair/a", "plus-second/none",
                                     "plus-pair/none"};
  const std::vector<std::string> masked{"plus-times/a", "plus-pair/a"};
  const std::vector<std::string> unmasked{"plus-second/none", "plus-pair/none"};
  for (const GroupCase& c : {GroupCase{"suite/medium/g.mtx", Mode::seq, all},
                             GroupCase{"suite/medium/g.mtx", Mode::kokkos, masked},
                             GroupCase{"suite/large/g.mtx", Mode::seq, unmasked},
                             GroupCase{"suite/large/g.mtx", Mode::kokkos, masked},
                             GroupCase{"other/g.mtx", Mode::seq, all}}) {
    Fixture f(c.mode);
    f.options.graph = std::filesystem::path(c.path);
    WorkerContext context = f.context();
    run_spgemm<MySpgemm>(context);
    EXPECT_EQ(f.keys(), c.keys) << c.path;
    // The run indices of the plan of the form start at 0 (15.3.5).
    for (std::size_t r = 0; r < f.sink.runs.size(); ++r) {
      EXPECT_EQ(f.sink.runs[r], r) << c.path;
    }
  }
}

TEST(SpgemmDriver, MaskedCaseInTheSeqFormOnALargeGraphIsAUsageError) {
  Fixture f(Mode::seq);
  f.options.graph = std::filesystem::path("suite/large/g.mtx");
  f.options.mode = Mode::seq;
  f.options.case_key = "plus-times";
  WorkerContext context = f.context();
  try {
    run_spgemm<MySpgemm>(context);
    FAIL() << "no usage error";
  } catch (const UsageError& error) {
    EXPECT_NE(std::string(error.what())
                  .find("on a graph of the group large, the sequential form runs only the cases "
                        "without a mask (plus-second/none, plus-pair/none)"),
              std::string::npos)
        << error.what();
  }
  EXPECT_TRUE(f.sink.events.empty());
}

// --- Registration and the semiring types (15.2.3, 15.2.4) ------------------------

TEST(SpgemmEntry, EntryOfTheSkeleton) {
  const VariantEntry e = entry<MySpgemm>();
  EXPECT_EQ(e.part, &part_info());
  EXPECT_EQ(e.variant, "main");
  EXPECT_EQ(e.forms, seq_and_kokkos);
  EXPECT_NE(e.run, nullptr);
  EXPECT_EQ(entry<FixedSpgemm>().variant, "fixed");
  EXPECT_EQ(entry<SharedInputs>().forms, kokkos_only);
  EXPECT_EQ(entry<SeqOnly>().forms, seq_only);
  EXPECT_EQ(entry<Unsorted>().forms, seq_only);
  // The entry takes the name of each test kernel of this file.
  EXPECT_EQ(entry<Duplicate>().variant, "duplicate");
  EXPECT_EQ(entry<BrokenRowPtr>().variant, "broken");
  EXPECT_EQ(entry<NoTimer>().variant, "no-timer");
  EXPECT_EQ(entry<Throws>().variant, "throws");
  EXPECT_EQ(entry<Invented>().variant, "invented");
  static_assert(Kernel<MySpgemm>);
  static_assert(!Kernel<int>);
}

// The order of TestSemiringTypes agrees with the descriptors (15.2.3): the
// value kind, the sides with values and the sentinel.
template <class S>
void expect_descriptor(const TestSemiringInfo& info) {
  using V = typename S::value_type;
  EXPECT_EQ(info.a_values, (!std::is_same_v<typename S::a_type, pattern_t>)) << info.key;
  EXPECT_EQ(info.b_values, (!std::is_same_v<typename S::x_type, pattern_t>)) << info.key;
  EXPECT_EQ(info.kind,
            (std::is_same_v<V, double> ? kernels::ValueKind::real : kernels::ValueKind::integer))
      << info.key;
  std::uint64_t zero = 0;
  kernels::ValueTraits<V>::write(S::zero(), &zero);
  EXPECT_EQ(info.zero_word, zero) << info.key;
  const V sentinel = detail::sentinel<V>(info);
  if constexpr (std::is_same_v<V, double>) {
    EXPECT_EQ(sentinel, 0.5) << info.key;
  } else {
    EXPECT_EQ(sentinel, std::numeric_limits<std::int64_t>::min()) << info.key;
  }
}

TEST(SpgemmEntry, TestSemiringTypesFollowTheDescriptors) {
  const auto infos = test_semirings();
  ASSERT_EQ(infos.size(), std::tuple_size_v<TestSemiringTypes>);
  for (std::size_t i = 0; i < infos.size(); ++i) {
    for_type_at<TestSemiringTypes>(i, [&]<class S>() { expect_descriptor<S>(infos[i]); });
  }
  EXPECT_EQ(infos[0].key, "plus-times");
  EXPECT_EQ(infos[1].key, "plus-pair");
  EXPECT_EQ(infos[2].key, "plus-second");
}

}  // namespace
}  // namespace sagmal::spgemm
