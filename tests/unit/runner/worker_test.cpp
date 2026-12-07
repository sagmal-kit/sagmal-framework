// Unit tests of the worker and its sinks with fakes (docs/architecture.md,
// 13.6, 13.9 and 13.10; ADR-009, point 6). No test starts Kokkos: a Kokkos
// form asks for a backend that the build does not have, which fails before
// the start.

#include "runner/worker.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "runner/channel.hpp"
#include "runner/sinks.hpp"
#include "runner_fakes.hpp"
#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/registry.hpp"
#include "sagmal/registry/internal/row.hpp"
#include "support/fake_clock.hpp"
#include "support/memory_opener.hpp"

namespace sagmal {
namespace {

using testing::kernel_part;

class NoGraphs final : public GraphReader {
 public:
  [[nodiscard]] LoadedGraph read(const GraphRequest& /*request*/) const override {
    throw InputError("g.mtx", "not used in this test");
  }
};

class NoReferences final : public ReferenceDataReader {
 public:
  [[nodiscard]] ReferenceData read(const std::filesystem::path& /*file*/,
                                   std::uint64_t /*hash*/) const override {
    throw InputError("g.ref", "not used in this test");
  }
  [[nodiscard]] std::optional<ReferenceData> read_if_exists(const std::filesystem::path& /*file*/,
                                                            std::uint64_t /*hash*/) const override {
    return std::nullopt;
  }
};

class NoResultFiles final : public ResultFiles {
 public:
  [[nodiscard]] std::uintmax_t free_bytes(const std::filesystem::path& /*folder*/) const override {
    return 0;
  }
  [[nodiscard]] std::unique_ptr<std::ostream> create_part(
      const std::filesystem::path& file) override {
    throw IoError(display_name(file), "not used in this test");
  }
  void commit(const std::filesystem::path& /*file*/) override {}
  void discard(const std::filesystem::path& /*file*/) noexcept override {}
};

// Records each call as one text line.
class RecordingSink final : public WorkerSink {
 public:
  void hello(const PartInfo& part, std::string_view variant, Mode mode, Backend backend) override {
    calls.push_back("hello " + std::string(part.name) + " " + std::string(variant) + " " +
                    std::string(mode_name(mode)) + " " + std::string(backend_name(backend)));
  }
  void identity(const InputIdentity& id, std::optional<int> threads,
                std::string_view device) override {
    calls.push_back("identity " + id.graph.name + " " + std::to_string(id.graph.hash) + " " +
                    (threads ? std::to_string(*threads) : "-") + " " + std::string(device));
  }
  void begin(std::size_t run) override { calls.push_back("begin " + std::to_string(run)); }
  void row(std::size_t run, std::span<const CsvField> fields) override {
    calls.push_back("row " + std::to_string(run));
    std::vector<std::string> text;
    for (const CsvField& f : fields) {
      text.push_back(channel_field(f));
    }
    rows.push_back(text);
  }
  void warning(std::string_view message) override {
    calls.push_back("warn " + std::string(message));
  }
  void error(std::string_view message) override { calls.push_back("fail " + std::string(message)); }
  void stop(StopKind kind, std::string_view message) override {
    calls.push_back("stop " + std::string(stop_kind_name(kind)) + " " + std::string(message));
  }
  void end() override { calls.emplace_back("end"); }

  [[nodiscard]] std::string field(std::size_t row, std::string_view column) const {
    const auto names = csv_columns(kernel_part);
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (names[i] == column) {
        return rows.at(row).at(i);
      }
    }
    return "<no column>";
  }

  std::vector<std::string> calls;
  std::vector<std::vector<std::string>> rows;
};

// The drivers of the fake variants. They calculate nothing (ADR-008).
void run_ok_rows(WorkerContext& context) {
  const auto cases = context.part.cases(context.options, context.files, context.cases_dir);
  const auto plan = plan_runs(cases, context.options.repetitions, context.row.mode);
  run_plan(context, plan, [](const PlannedRun& /*run*/) { return RunOutcome{}; });
}

void driver_rows(WorkerContext& context) { run_ok_rows(context); }

void driver_identity(WorkerContext& context) {
  InputIdentity id;
  id.graph.name = "g.mtx";
  id.graph.hash = 0xab;
  id.vertices = 4;
  id.entries = 8;
  context.sink.identity(id, std::nullopt, "");
  run_ok_rows(context);
}

void driver_warns(WorkerContext& context) {
  context.log.warn("g.mtx: 2 self-loops removed");
  run_ok_rows(context);
}

void driver_input_error(WorkerContext& /*context*/) {
  throw InputError("g.mtx", PositionKind::line, 3, "a broken line");
}

void driver_io_error(WorkerContext& /*context*/) { throw IoError("g.ref", "cannot read the file"); }

void driver_environment_error(WorkerContext& /*context*/) {
  throw EnvironmentError("the device is absent");
}

void driver_late_error(WorkerContext& context) {
  context.sink.begin(0);
  throw InputError("g.mtx", "late");
}

class WorkerTest : public ::testing::Test {
 protected:
  WorkerTest() {
    registry.add(VariantEntry{&kernel_part, "rows", seq_and_kokkos, &driver_rows});
    registry.add(VariantEntry{&kernel_part, "identity", seq_only, &driver_identity});
    registry.add(VariantEntry{&kernel_part, "warns", seq_only, &driver_warns});
    registry.add(VariantEntry{&kernel_part, "input", seq_only, &driver_input_error});
    registry.add(VariantEntry{&kernel_part, "io", seq_only, &driver_io_error});
    registry.add(VariantEntry{&kernel_part, "environment", seq_only, &driver_environment_error});
    registry.add(VariantEntry{&kernel_part, "late", seq_only, &driver_late_error});
    registry.add(VariantEntry{&kernel_part, "kokkosonly", kokkos_only, &driver_rows});
    options.part = "spmv";
    options.mode = Mode::seq;
    options.repetitions = 1;
    options.worker = true;
    options.channel = 3;
    options.graph = GraphSource{std::filesystem::path("/data/g.mtx")};
    files.add_file("/proc/cpuinfo", "processor\t: 0\nmodel name\t: Test CPU 3000\n");
  }

  int run(std::string_view variant, WorkerSink& the_sink) {
    options.variants = {std::string(variant)};
    Worker worker(registry, graphs, references, files, result_files, clock, log, the_sink, info,
                  "/cases");
    return worker.run(options);
  }
  int run(std::string_view variant) { return run(variant, sink); }

  Registry registry;
  NoGraphs graphs;
  NoReferences references;
  testing::MemoryOpener files;
  NoResultFiles result_files;
  testing::FakeClock clock;
  std::ostringstream err;
  Log log{err};
  BuildInfo info{"0.1.0", "unknown", "GNU 15.2.0", "Debug", "5.2.2"};
  RecordingSink sink;
  RunOptions options;
};

TEST_F(WorkerTest, SendsHelloIdentityRowsAndEnd) {
  EXPECT_EQ(run("rows"), 0);
  const std::vector<std::string> expected{
      "hello spmv rows seq " + std::string(backend_name(default_backend())),
      "identity g.mtx 0 - ",
      "begin 0",
      "row 0",
      "begin 1",
      "row 1",
      "end"};
  EXPECT_EQ(sink.calls, expected);
  EXPECT_EQ(sink.field(0, "graph"), "g.mtx");
  EXPECT_EQ(sink.field(0, "graph_hash"), "");
  EXPECT_EQ(sink.field(0, "cpu"), "Test CPU 3000");
  EXPECT_EQ(sink.field(1, "p_mask"), "random");
  EXPECT_EQ(sink.field(0, "status"), "ok");
}

TEST_F(WorkerTest, IdentityOfTheDriverReachesTheRows) {
  EXPECT_EQ(run("identity"), 0);
  EXPECT_EQ(sink.calls.at(1), "identity g.mtx 171 - ");
  EXPECT_EQ(sink.field(0, "graph_hash"), "00000000000000ab");
  EXPECT_EQ(sink.field(0, "vertices"), "4");
  EXPECT_EQ(sink.field(1, "entries"), "8");
}

TEST_F(WorkerTest, CallWithoutAGraphSendsAnEmptyIdentity) {
  options.graph.reset();
  EXPECT_EQ(run("rows"), 0);
  EXPECT_EQ(sink.calls.at(1), "identity  0 - ");
  EXPECT_EQ(sink.field(0, "p_input"), "small");
}

TEST_F(WorkerTest, UnknownCpuModel) {
  files = testing::MemoryOpener();
  EXPECT_EQ(run("rows"), 0);
  EXPECT_EQ(sink.field(0, "cpu"), "unknown");
}

TEST_F(WorkerTest, InputErrorGivesStopInput) {
  EXPECT_EQ(run("input"), 1);
  EXPECT_EQ(sink.calls.back(), "stop input g.mtx:3: a broken line");
  EXPECT_EQ(sink.calls.size(), 2U);  // hello, stop; no end
}

TEST_F(WorkerTest, IoErrorGivesStopInput) {
  EXPECT_EQ(run("io"), 1);
  EXPECT_EQ(sink.calls.back(), "stop input g.ref: cannot read the file");
}

TEST_F(WorkerTest, EnvironmentErrorGivesStopEnvironment) {
  EXPECT_EQ(run("environment"), 3);
  EXPECT_EQ(sink.calls.back(), "stop environment the device is absent");
}

TEST_F(WorkerTest, KokkosBackendThatIsAbsentGivesStopEnvironment) {
  if (backend_compiled(Backend::cuda)) {
    GTEST_SKIP() << "the build has Cuda";
  }
  options.mode = Mode::kokkos;
  options.backend = Backend::cuda;
  EXPECT_EQ(run("rows"), 3);
  EXPECT_EQ(sink.calls.front(), "hello spmv rows kokkos Cuda");
  EXPECT_NE(sink.calls.back().find("stop environment the backend Cuda is not in this build"),
            std::string::npos);
}

TEST_F(WorkerTest, InputErrorAfterTheFirstRunLeavesTheWorker) {
  EXPECT_THROW(static_cast<void>(run("late")), InputError);
  EXPECT_NE(sink.calls.back(), "end");
}

TEST_F(WorkerTest, WrongUseIsAUsageError) {
  EXPECT_THROW(static_cast<void>(run("nope")), UsageError);
  options.part = "sv";
  EXPECT_THROW(static_cast<void>(run("rows")), UsageError);
  options.part = "spmv";
  EXPECT_THROW(static_cast<void>(run("kokkosonly")), UsageError);
  options.mode = Mode::kokkos;
  EXPECT_THROW(static_cast<void>(run("input")), UsageError);
  EXPECT_TRUE(sink.calls.empty());
}

TEST_F(WorkerTest, LogLinesGoThroughTheForwardFunction) {
  log.set_forward([this](Marker marker, std::string_view message) {
    if (marker == Marker::warn) {
      sink.warning(message);
    } else {
      sink.error(message);
    }
  });
  EXPECT_EQ(run("warns"), 0);
  EXPECT_EQ(sink.calls.at(1), "warn g.mtx: 2 self-loops removed");
  EXPECT_EQ(err.str(), "");
}

TEST(ChannelSink, WritesOneLineForEachMessage) {
  std::string out;
  ChannelSink sink([&out](std::string_view bytes) {
    out += bytes;
    return true;
  });
  sink.hello(kernel_part, "main", Mode::kokkos, Backend::openmp);
  InputIdentity id;
  id.graph.name = "g.mtx";
  id.graph.hash = 0xab;
  id.vertices = 4;
  id.entries = 8;
  sink.identity(id, 2, "");
  sink.begin(0);
  const std::vector<CsvField> fields{CsvField{std::string("a,b")}, CsvField{},
                                     CsvField{std::int64_t{3}}};
  sink.row(0, fields);
  sink.warning("w\tx");
  sink.error("f");
  sink.stop(StopKind::input, "s");
  sink.end();
  EXPECT_EQ(out,
            "hello\t1\tspmv\tmain\tkokkos\tOpenMP\n"
            "identity\tg.mtx\tfile\t\t00000000000000ab\t4\t8\t2\t\n"
            "begin\t0\n"
            "row\t0\ta,b\t\t3\n"
            "warn\tw x\n"
            "fail\tf\n"
            "stop\tinput\ts\n"
            "end\n");
}

TEST(ChannelSink, IdentityWithoutAGraphHasEmptyGraphFields) {
  std::string out;
  ChannelSink sink([&out](std::string_view bytes) {
    out += bytes;
    return true;
  });
  sink.identity(InputIdentity{}, std::nullopt, "");
  EXPECT_EQ(out, "identity\t\t\t\t\t\t\t\t\n");
}

TEST(ChannelSink, FailedWriteThrows) {
  ChannelSink sink([](std::string_view /*bytes*/) { return false; });
  EXPECT_THROW(sink.end(), ChannelWriteError);
}

TEST_F(WorkerTest, DirectModeWritesRowsAndTheSummary) {
  options.channel.reset();
  testing::MemoryWriterFactory writers;
  DirectSink direct(writers, options, files, "/cases", log, clock, "/bin/runner");
  EXPECT_EQ(run("rows", direct), 0);
  std::ostringstream summary;
  EXPECT_EQ(direct.finish(summary), 0);
  EXPECT_EQ(writers.rows.size(), 2U);
  EXPECT_EQ(writers.field(1, "status"), "ok");
  EXPECT_NE(summary.str().find("Runs: 2 total, 2 passed, 0 failed, 0 skipped"), std::string::npos);
}

TEST_F(WorkerTest, DirectModeStopEnvironmentGivesThree) {
  options.channel.reset();
  testing::MemoryWriterFactory writers;
  DirectSink direct(writers, options, files, "/cases", log, clock, "runner");
  EXPECT_EQ(run("environment", direct), 3);
  std::ostringstream summary;
  EXPECT_EQ(direct.finish(summary), 3);
  EXPECT_NE(err.str().find("[FAIL] the device is absent"), std::string::npos);
}

TEST(DirectSink, FailedRowGivesExitCodeOneAndTheRepeatLine) {
  testing::MemoryWriterFactory writers;
  const testing::MemoryOpener files{};
  const testing::FakeClock clock{};
  std::ostringstream err;
  Log log(err);
  RunOptions options;
  options.part = "spmv";
  options.variants = {"main"};
  options.mode = Mode::seq;
  options.repetitions = 1;
  options.worker = true;
  DirectSink direct(writers, options, files, "/cases", log, clock, "runner");
  direct.hello(kernel_part, "main", Mode::seq, Backend::serial);
  const auto names = csv_columns(kernel_part);
  std::vector<CsvField> fields(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (names[i] == "status") {
      fields[i] = std::string("fail");
    } else if (names[i] == "failure") {
      fields[i] = std::string("wrong_result");
    } else if (names[i] == "message") {
      fields[i] = std::string("K1.2: row 1");
    }
  }
  direct.row(1, fields);
  direct.end();
  std::ostringstream summary;
  EXPECT_EQ(direct.finish(summary), 1);
  EXPECT_NE(err.str().find("[FAIL] spmv main seq plus-times/random: K1.2: row 1"),
            std::string::npos);
  EXPECT_NE(err.str().find("[INFO] repeat: runner --part spmv --variant main --mode seq --case "
                           "plus-times/random"),
            std::string::npos);
  EXPECT_EQ(err.str().find("--worker"), std::string::npos);
}

}  // namespace
}  // namespace sagmal
