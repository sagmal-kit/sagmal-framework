// The typed driver of K1 (docs/architecture.md, 13.4, 13.17, 13.18, 13.22 and
// 13.23) with the public skeleton and test kernels that calculate no product
// (ADR-008, point 1). The main of the program starts Kokkos.

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/fingerprint.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/kernels/spmv.hpp"
#include "spmv.hpp"  // skeletons/spmv.hpp: MySpmv
#include "support/fake_clock.hpp"
#include "support/fake_result_files.hpp"
#include "support/memory_opener.hpp"
#include "support/optional_value.hpp"

namespace sagmal::spmv {
namespace {

// --- Test kernels: no product (ADR-008, point 1) ----------------------------

// No timer line.
struct NoTimer {
  static constexpr std::string_view variant = "no-timer";
  static constexpr Forms forms = seq_and_kokkos;
  template <Semiring S>
  static void seq(CsrView<typename S::a_type> /*A*/, std::span<const typename S::x_type> /*x*/,
                  std::span<typename S::value_type> /*y*/, std::span<const mask_t> /*mask*/) {}
  template <Semiring S, class Space>
  static void kokkos(const Space& /*exec*/, DeviceCsr<typename S::a_type, Space> /*A*/,
                     Kokkos::View<const typename S::x_type*, Space> /*x*/,
                     Kokkos::View<typename S::value_type*, Space> /*y*/,
                     Kokkos::View<const mask_t*, Space> /*mask*/) {}
};

// Throws after the timer line.
struct Throws {
  static constexpr std::string_view variant = "throws";
  static constexpr Forms forms = seq_only;
  template <Semiring S>
  static void seq(CsrView<typename S::a_type> /*A*/, std::span<const typename S::x_type> /*x*/,
                  std::span<typename S::value_type> /*y*/, std::span<const mask_t> /*mask*/) {
    const KernelTimer timer;
    throw std::runtime_error("the kernel gave up");
  }
};

// Writes zero() into each row with mask 0: a K1.1 error, no product.
struct WritesMaskedRows {
  static constexpr std::string_view variant = "masked";
  static constexpr Forms forms = seq_only;
  template <Semiring S>
  static void seq(CsrView<typename S::a_type> /*A*/, std::span<const typename S::x_type> /*x*/,
                  std::span<typename S::value_type> y, std::span<const mask_t> mask) {
    const KernelTimer timer;
    for (std::size_t i = 0; i < mask.size(); ++i) {
      if (mask[i] == 0) {
        y[i] = S::zero();
      }
    }
  }
};

// The skeleton with only the sequential form.
struct SeqOnly : MySpmv {
  static constexpr std::string_view variant = "seq-only";
  static constexpr Forms forms = seq_only;
};

// --- Fakes ---------------------------------------------------------------------

class FakeSink final : public RunSink {
 public:
  void identity(const InputIdentity& id, std::optional<int> threads,
                std::string_view /*device*/) override {
    events.push_back("identity " + id.graph.name);
    identity_threads = threads;
  }
  void begin(std::size_t run) override { events.push_back("begin " + std::to_string(run)); }
  void row(std::size_t /*run*/, std::span<const CsvField> fields) override {
    rows.emplace_back(fields.begin(), fields.end());
  }
  void warning(std::string_view message) override {
    events.push_back("warn " + std::string(message));
  }
  void error(std::string_view message) override { errors.emplace_back(message); }
  void stop(StopKind /*kind*/, std::string_view message) override {
    events.push_back("stop " + std::string(message));
  }
  void end() override { events.emplace_back("end"); }

  std::vector<std::string> events;
  std::vector<std::string> errors;
  std::vector<std::vector<CsvField>> rows;
  std::optional<int> identity_threads;
};

class OneGraph final : public GraphReader {
 public:
  [[nodiscard]] LoadedGraph read(const GraphRequest& request) const override {
    last = request;
    // A directed 3-vertex graph: 0 -> 1, 1 -> 0, 1 -> 2; row 2 is empty.
    CsrMatrix<pattern_t> structure(3, 3, {0, 1, 3, 3}, {1, 0, 2});
    LoadedGraph loaded;
    loaded.graph = Graph(std::move(structure), {2.0, 3.0, 4.0});
    loaded.identity = GraphIdentity{"g.mtx", SourceKind::file, "", 0xabcU};
    return loaded;
  }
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

const std::filesystem::path cases_dir = "cases";
const std::filesystem::path folder = "cases/spmv";

// Small cases with fixed data. The expected values are invented: no test
// calculates a product.
void add_small_cases(testing::MemoryOpener& files) {
  files.add_file(folder / "cases.txt",
                 "sagmal-cases 1\npart spmv\nseed 1\n"
                 "tiny/plus-times/random plus-times random tiny/tiny.mtx tiny/plus-times/x.txt "
                 "tiny/mask-random.txt tiny/plus-times/random.expected.txt\n"
                 "tiny/plus-times/zeros plus-times zeros tiny/tiny.mtx tiny/plus-times/x.txt "
                 "tiny/mask-zeros.txt tiny/plus-times/zeros.expected.txt\n"
                 "empty/min-second/none min-second none empty/empty.mtx empty/min-second/x.txt - "
                 "empty/min-second/none.expected.txt\n");
  files.add_file(folder / "tiny/tiny.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n2 3 2\n1 1 5\n2 3 7\n");
  files.add_file(folder / "tiny/plus-times/x.txt", "sagmal-vector 1 real 3\n0 1\n1 -2\n2 3\n");
  files.add_file(folder / "tiny/mask-random.txt", "sagmal-vector 1 mask 2\n0 1\n1 0\n");
  files.add_file(folder / "tiny/mask-zeros.txt", "sagmal-vector 1 mask 2\n0 0\n1 0\n");
  files.add_file(folder / "tiny/plus-times/random.expected.txt",
                 "sagmal-vector 1 real 2\n0 5\n1 .\n");
  files.add_file(folder / "tiny/plus-times/zeros.expected.txt",
                 "sagmal-vector 1 real 2\n0 .\n1 .\n");
  files.add_file(folder / "empty/empty.mtx",
                 "%%MatrixMarket matrix coordinate integer general\n0 4 0\n");
  files.add_file(folder / "empty/min-second/x.txt", "sagmal-vector 1 int 4\n0 1\n1 2\n2 3\n3 4\n");
  files.add_file(folder / "empty/min-second/none.expected.txt", "sagmal-vector 1 int 0\n");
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
  RowContext row{build_info(), "spmv", "main", Mode::seq,    default_backend(),
                 std::nullopt, "",     "cpu",  std::nullopt, 1};
  testing::FakeResultFiles result_files;
  std::optional<KokkosSession> session;

  WorkerContext context(ResultFiles& results) {
    return WorkerContext{options, part_info(), row.variant, graphs,  references, files,  clock,
                         log,     sink,        row,         results, cases_dir,  session};
  }
  WorkerContext context() { return context(result_files); }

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
};

// --- Small cases -------------------------------------------------------------------

void expect_skeleton_small_rows(const Fixture& f) {
  ASSERT_EQ(f.sink.rows.size(), 3U);
  // tiny/plus-times/random: row 0 keeps the sentinel.
  EXPECT_EQ(f.field(0, "status"), "fail");
  EXPECT_EQ(f.field(0, "failure"), "wrong_result");
  EXPECT_EQ(f.field(0, "message"),
            "K1.2: case tiny/plus-times/random, row 0: expected 5, calculated 0.5");
  EXPECT_EQ(f.field(0, "graph"), "tiny.mtx");
  EXPECT_EQ(f.field(0, "graph_source"), "file");
  EXPECT_FALSE(f.field(0, "graph_hash").empty());
  EXPECT_EQ(f.field(0, "vertices"), "2");
  EXPECT_EQ(f.field(0, "entries"), "2");
  EXPECT_EQ(f.field(0, "seed"), "1");
  EXPECT_EQ(f.field(0, "p_semiring"), "plus-times");
  EXPECT_EQ(f.field(0, "p_mask"), "random");
  EXPECT_EQ(f.field(0, "p_input"), "small");
  EXPECT_EQ(f.field(0, "kernel_time_s"), "");
  EXPECT_FALSE(f.field(0, "time_s").empty());
  // tiny/plus-times/zeros and empty/...: no checked row, so the skeleton is ok.
  EXPECT_EQ(f.field(1, "status"), "ok") << f.field(1, "message");
  EXPECT_EQ(f.field(2, "status"), "ok") << f.field(2, "message");
  EXPECT_EQ(f.field(2, "graph"), "empty.mtx");
  EXPECT_EQ(f.field(2, "vertices"), "0");
  EXPECT_NE(f.field(0, "graph_hash"), f.field(2, "graph_hash"));
}

TEST(KernelsDriver, SkeletonSeqOnSmallCases) {
  Fixture f(Mode::seq);
  WorkerContext context = f.context();
  run_spmv<MySpmv>(context);
  ASSERT_FALSE(f.sink.events.empty());
  EXPECT_EQ(f.sink.events.front(), "identity small");
  expect_skeleton_small_rows(f);
  EXPECT_EQ(f.field(0, "transfer_in_s"), "");
}

TEST(KernelsDriver, SkeletonKokkosOnSmallCases) {
  Fixture f(Mode::kokkos);
  WorkerContext context = f.context();
  run_spmv<MySpmv>(context);
  expect_skeleton_small_rows(f);
  EXPECT_FALSE(f.field(0, "transfer_in_s").empty());
  EXPECT_FALSE(f.field(0, "transfer_out_s").empty());
}

TEST(KernelsDriver, NoTimerLineFailsT) {
  for (const Mode mode : {Mode::seq, Mode::kokkos}) {
    Fixture f(mode);
    f.options.case_key = "tiny/plus-times/zeros";
    WorkerContext context = f.context();
    run_spmv<NoTimer>(context);
    ASSERT_EQ(f.sink.rows.size(), 1U);
    EXPECT_EQ(f.field(0, "status"), "fail");
    EXPECT_EQ(f.field(0, "message"),
              "timer line: 0 kernel calls; the first line of each kernel function must be the "
              "timer line");
  }
}

TEST(KernelsDriver, ThrowingKernelGivesException) {
  Fixture f(Mode::seq);
  f.options.repetitions = 2;
  WorkerContext context = f.context();
  run_spmv<Throws>(context);
  ASSERT_EQ(f.sink.rows.size(), 6U);
  for (std::size_t r = 0; r < 6; ++r) {
    EXPECT_EQ(f.field(r, "status"), "fail");
    EXPECT_EQ(f.field(r, "failure"), "exception");
    EXPECT_EQ(f.field(r, "message"), "the kernel gave up");
    EXPECT_EQ(f.field(r, "time_s"), "");
  }
  EXPECT_EQ(f.field(5, "repetition"), "1");
}

TEST(KernelsDriver, WriteIntoAMaskedRowFailsK11) {
  Fixture f(Mode::seq);
  f.options.case_key = "tiny";
  WorkerContext context = f.context();
  run_spmv<WritesMaskedRows>(context);
  ASSERT_EQ(f.sink.rows.size(), 2U);
  EXPECT_EQ(f.field(0, "message"), "K1.1: row 1 has mask 0 and was changed from 0.5 to 0");
  EXPECT_EQ(f.field(1, "message"), "K1.1: row 0 has mask 0 and was changed from 0.5 to 0");
}

TEST(KernelsDriver, FormNotStatedGivesSkip) {
  Fixture f(Mode::kokkos);
  WorkerContext context = f.context();
  run_spmv<SeqOnly>(context);
  ASSERT_EQ(f.sink.rows.size(), 3U);
  EXPECT_EQ(f.field(0, "status"), "skip");
  EXPECT_EQ(f.field(0, "message"), "the variant does not supply the Kokkos form");
  EXPECT_EQ(f.field(0, "graph"), "tiny.mtx");
}

TEST(KernelsDriver, MissingCaseFolderIsAnInputError) {
  Fixture f(Mode::seq);
  f.files = testing::MemoryOpener();
  WorkerContext context = f.context();
  EXPECT_THROW(run_spmv<MySpmv>(context), InputError);
  EXPECT_TRUE(f.sink.rows.empty());
  EXPECT_TRUE(f.sink.events.empty());
}

// --- A graph ------------------------------------------------------------------------

TEST(KernelsDriver, GraphWithoutReferenceDataGivesSkipAfterTAndK11) {
  Fixture f(Mode::seq);
  f.options.graph = std::filesystem::path("data/g.mtx");
  f.options.seed = 4;
  f.row.seed = 4;
  WorkerContext context = f.context();
  run_spmv<MySpmv>(context);
  ASSERT_TRUE(f.graphs.last.has_value());
  const auto& request = testing::value_of(f.graphs.last);
  EXPECT_EQ(request.direction, Direction::as_stored);
  EXPECT_EQ(request.weights, Weights::file_or_seed);
  EXPECT_EQ(request.seed, 4U);
  EXPECT_EQ(f.references.asked, (std::vector<std::string>{"data/g.ref"}));
  EXPECT_EQ(f.sink.events.front(), "identity g.mtx");
  ASSERT_EQ(f.sink.rows.size(), 10U);
  for (std::size_t r = 0; r < 10; ++r) {
    EXPECT_EQ(f.field(r, "status"), "skip") << r;
    EXPECT_EQ(f.field(r, "message"), "no reference data for this graph");
    EXPECT_EQ(f.field(r, "graph"), "g.mtx");
    EXPECT_EQ(f.field(r, "graph_hash"), "0000000000000abc");
    EXPECT_EQ(f.field(r, "vertices"), "3");
    EXPECT_EQ(f.field(r, "entries"), "3");
    EXPECT_EQ(f.field(r, "p_input"), "graph");
    EXPECT_EQ(f.field(r, "seed"), "4");
  }
  EXPECT_EQ(f.field(9, "p_semiring"), "max-weight-index");
}

TEST(KernelsDriver, GraphWithAFingerprintNamesTheBlock) {
  Fixture f(Mode::kokkos);
  f.options.graph = std::filesystem::path("g.mtx");
  f.options.reference = std::filesystem::path("other.ref");
  f.options.case_key = "plus-times/none";
  ReferenceData data(0xabc, 1);
  data.add_integer("spmv", "input-rule", 1);
  // An invented result {1, 2, 3}: the skeleton keeps the sentinel in row 0,
  // which is block 21 for 3 rows (13.19).
  const std::vector<std::uint64_t> invented{canonical_bits(1), canonical_bits(2),
                                            canonical_bits(3)};
  std::vector<FingerprintEntry> entries;
  entries.reserve(3);
  for (index_t i = 0; i < 3; ++i) {
    entries.push_back(
        {i, 0, std::span<const std::uint64_t>(invented).subspan(static_cast<std::size_t>(i), 1)});
  }
  const Fingerprint expected = fingerprint(3, entries);
  data.add_fingerprint("spmv", "plus-times/none", expected);
  f.references.data = data;
  WorkerContext context = f.context();
  run_spmv<MySpmv>(context);
  EXPECT_EQ(f.references.asked, (std::vector<std::string>{"other.ref"}));
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "fail");
  const std::string prefix =
      "K1.2: case plus-times/none, block 21 (rows 0 to 0): expected block hash " +
      text::format_hex16(expected.blocks[21]) + ", calculated ";
  EXPECT_EQ(f.field(0, "message").rfind(prefix, 0), 0U) << f.field(0, "message");
  EXPECT_NE(f.field(0, "message").find("; seed 1"), std::string::npos);
}

TEST(KernelsDriver, GeneratorWithoutReferenceAsksNoFile) {
  Fixture f(Mode::seq);
  f.options.graph = GeneratorSpec{};
  f.options.case_key = "min-second/random";
  WorkerContext context = f.context();
  run_spmv<MySpmv>(context);
  EXPECT_TRUE(f.references.asked.empty());
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "skip");
}

TEST(KernelsDriver, MissingReferenceFileIsAnIoError) {
  Fixture f(Mode::seq);
  f.options.graph = std::filesystem::path("g.mtx");
  f.options.reference = std::filesystem::path("none.ref");
  WorkerContext context = f.context();
  EXPECT_THROW(run_spmv<MySpmv>(context), IoError);
  EXPECT_TRUE(f.sink.rows.empty());
}

// --- The full result (13.23) -----------------------------------------------------------

TEST(KernelsDriver, ResultFileOfTheFirstFailedRepetition) {
  Fixture f(Mode::seq);
  f.options.repetitions = 3;
  f.options.result_dir = std::filesystem::path("out");
  testing::FakeResultFiles results;
  WorkerContext context = f.context(results);
  run_spmv<MySpmv>(context);
  // Three cases: the failed one is written once (repetition 0); the two ok
  // cases are written for repetition 0.
  EXPECT_EQ(results.committed.size(), 3U);
  ASSERT_EQ(results.files.count("spmv.main.seq.small.tiny.plus-times.random.txt"), 1U);
  EXPECT_EQ(results.files["spmv.main.seq.small.tiny.plus-times.random.txt"],
            "sagmal-vector 1 real 2\n0 0.5\n1 .\n");
  EXPECT_EQ(results.files["spmv.main.seq.small.empty.min-second.none.txt"],
            "sagmal-vector 1 int 0\n");
}

TEST(KernelsDriver, ResultFileWithoutSpaceKeepsTheVerdict) {
  Fixture f(Mode::seq);
  f.options.case_key = "tiny/plus-times/zeros";
  f.options.result_dir = std::filesystem::path("out");
  f.result_files.free = 10;
  WorkerContext context = f.context();
  run_spmv<MySpmv>(context);
  ASSERT_EQ(f.sink.rows.size(), 1U);
  EXPECT_EQ(f.field(0, "status"), "ok");
  ASSERT_EQ(f.sink.errors.size(), 1U);
  EXPECT_EQ(f.sink.errors[0],
            "not enough space for the result file spmv.main.seq.small.tiny.plus-times.zeros.txt "
            "(about 1 MB)");
  EXPECT_TRUE(f.result_files.committed.empty());
}

TEST(KernelsDriver, ResultFileWriteFailureDiscardsThePart) {
  Fixture f(Mode::kokkos);
  f.options.case_key = "tiny/plus-times/zeros";
  f.options.result_dir = std::filesystem::path("out");
  f.result_files.fail_create = true;
  WorkerContext context = f.context();
  run_spmv<MySpmv>(context);
  EXPECT_EQ(f.field(0, "status"), "ok");
  const std::string name = "spmv.main.kokkos-" + std::string(backend_name(default_backend())) +
                           ".small.tiny.plus-times.zeros.txt";
  ASSERT_EQ(f.sink.errors.size(), 1U);
  EXPECT_EQ(f.sink.errors[0], "cannot write the result file " + name + ": cannot open the file");
  EXPECT_EQ(f.result_files.discarded, (std::vector<std::string>{name}));
}

// --- Registration (13.3) ------------------------------------------------------------------

TEST(KernelsEntry, EntryOfTheSkeleton) {
  const VariantEntry e = entry<MySpmv>();
  EXPECT_EQ(e.part, &part_info());
  EXPECT_EQ(e.variant, "main");
  EXPECT_EQ(e.forms, seq_and_kokkos);
  EXPECT_NE(e.run, nullptr);
  EXPECT_EQ(entry<NoTimer>().variant, "no-timer");
  EXPECT_EQ(entry<Throws>().variant, "throws");
  EXPECT_EQ(entry<WritesMaskedRows>().variant, "masked");
  EXPECT_EQ(entry<SeqOnly>().variant, "seq-only");
  EXPECT_EQ(entry<SeqOnly>().forms, seq_only);
  static_assert(Kernel<MySpmv>);
  static_assert(!Kernel<int>);
}

}  // namespace
}  // namespace sagmal::spmv
