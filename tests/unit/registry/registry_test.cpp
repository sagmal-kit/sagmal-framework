// Tests of the module registry: the registry of variants, the run plan, the
// rows and the driver loop (docs/architecture.md, 13.3, 13.4 and 13.7).

#include "sagmal/registry/internal/registry.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <ostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/row.hpp"
#include "support/fake_clock.hpp"
#include "support/memory_opener.hpp"
#include "support/optional_value.hpp"

namespace sagmal {
namespace {

// Two parts in the form of 13.7: one with p_ columns (a kernel), one with
// measures (a graph algorithm).
constexpr std::array<std::string_view, 4> kernel_columns{"p_semiring", "p_mask", "p_input",
                                                         "extra"};
constexpr std::array<std::string_view, 4> problem_columns{"c_kernel_calls", "c_rounds",
                                                          "q_components", "extra"};

std::vector<PlannedCase> no_cases(const RunOptions& /*options*/, const InputOpener& /*files*/,
                                  const std::filesystem::path& /*cases_dir*/) {
  return {};
}

const PartInfo kernel_part{"spmv", kernel_columns, true, &no_cases};
const PartInfo problem_part{"fastsv", problem_columns, false, &no_cases};

void driver_a(WorkerContext& /*context*/) {}
void driver_b(WorkerContext& /*context*/) {}

const BuildInfo build{"0.1.0", "unknown", "GNU 15.2.0", "Debug", "5.2.2"};

// The value of one field as text, as the CSV writer formats it.
std::string text_of(const CsvField& field) { return format_csv_field(field); }

std::size_t column_index(const PartInfo& part, std::string_view name) {
  const auto columns = csv_columns(part);
  for (std::size_t k = 0; k < columns.size(); ++k) {
    if (columns[k] == name) {
      return k;
    }
  }
  throw std::out_of_range(std::string(name));
}

std::string field(const std::vector<CsvField>& row, const PartInfo& part, std::string_view name) {
  return text_of(row.at(column_index(part, name)));
}

RowContext seq_row() {
  return RowContext{build,        "spmv", "main",     Mode::seq,    Backend::automatic,
                    std::nullopt, "",     "Some CPU", std::nullopt, 1};
}

// --- Forms -------------------------------------------------------------

TEST(Forms, BitsAndNames) {
  EXPECT_TRUE(has_seq(seq_only));
  EXPECT_FALSE(has_kokkos(seq_only));
  EXPECT_FALSE(has_seq(kokkos_only));
  EXPECT_TRUE(has_kokkos(kokkos_only));
  EXPECT_TRUE(has_seq(seq_and_kokkos));
  EXPECT_TRUE(has_kokkos(seq_and_kokkos));
  EXPECT_EQ(forms_name(seq_only), "seq_only");
  EXPECT_EQ(forms_name(kokkos_only), "kokkos_only");
  EXPECT_EQ(forms_name(seq_and_kokkos), "seq_and_kokkos");
  static_assert(has_seq(Forms::seq_and_kokkos));
}

// --- Registry ----------------------------------------------------------

TEST(Registry, AddsInOrderAndFindsParts) {
  Registry registry;
  registry.add(VariantEntry{&kernel_part, "main", seq_and_kokkos, &driver_a});
  registry.add(VariantEntry{&problem_part, "main", seq_only, &driver_b});
  registry.add(VariantEntry{&kernel_part, "csr-2", kokkos_only, &driver_b});
  ASSERT_EQ(registry.entries().size(), 3U);
  EXPECT_EQ(registry.entries()[2].variant, "csr-2");
  EXPECT_TRUE(registry.problems().empty());
  EXPECT_EQ(registry.find_part("spmv"), &kernel_part);
  EXPECT_EQ(registry.find_part("fastsv"), &problem_part);
  EXPECT_EQ(registry.find_part("sv"), nullptr);
  const auto variants = registry.variants_of("spmv");
  ASSERT_EQ(variants.size(), 2U);
  EXPECT_EQ(variants[0]->variant, "main");
  EXPECT_EQ(variants[1]->variant, "csr-2");
  EXPECT_TRUE(registry.variants_of("sv").empty());
}

TEST(Registry, KeepsProblemsAsText) {
  Registry registry;
  registry.add(VariantEntry{&kernel_part, "main", seq_only, &driver_a});
  registry.add(VariantEntry{&kernel_part, "main", kokkos_only, &driver_b});
  registry.add(VariantEntry{&kernel_part, "Main", seq_only, &driver_a});
  registry.add(VariantEntry{&problem_part, "main", seq_only, &driver_a});
  registry.add(VariantEntry{nullptr, "x", seq_only, &driver_a});
  EXPECT_EQ(registry.entries().size(), 2U);
  EXPECT_EQ(registry.problems(),
            (std::vector<std::string>{
                "two variants of part 'spmv' have the name 'main'",
                "the variant name 'Main' of part 'spmv' is not valid; a variant name is "
                "[a-z0-9][a-z0-9_-]{0,63}",
                "a registration has no part or no driver"}));
}

TEST(Registry, ProgramRegistryAndRegistration) {
  EXPECT_EQ(&registry(), &registry());
  const std::size_t before = registry().entries().size();
  const Registration registration(VariantEntry{&problem_part, "by-object", seq_only, &driver_a});
  ASSERT_EQ(registry().entries().size(), before + 1);
  EXPECT_EQ(registry().entries().back().variant, "by-object");
}

TEST(Registry, PartNames) {
  EXPECT_EQ(part_names.size(), 11U);
  for (const std::string_view name : part_names) {
    EXPECT_TRUE(is_part_name(name)) << name;
  }
  EXPECT_FALSE(is_part_name("cc"));
  EXPECT_FALSE(is_part_name("SPMV"));
}

TEST(Registry, UniqueNames) {
  [[maybe_unused]] const int SAGMAL_UNIQUE_NAME(value_) = 1;
  [[maybe_unused]] const int SAGMAL_UNIQUE_NAME(value_) = 2;  // a second name in the same scope
  SUCCEED();
}

// --- Plan --------------------------------------------------------------

std::vector<PlannedCase> keyed_cases(std::initializer_list<std::string_view> keys) {
  std::vector<PlannedCase> cases;
  for (const std::string_view key : keys) {
    cases.push_back(PlannedCase{std::string(key), {}, std::nullopt});
  }
  return cases;
}

TEST(Plan, EachCaseThenItsRepetitions) {
  const auto cases = keyed_cases({"a", "b"});
  for (const Mode mode : {Mode::seq, Mode::kokkos}) {
    const auto plan = plan_runs(cases, 3, mode);
    ASSERT_EQ(plan.size(), 6U);
    for (std::size_t k = 0; k < plan.size(); ++k) {
      EXPECT_EQ(plan[k].index, k);
      EXPECT_EQ(plan[k].the_case, &cases[k / 3]);
      EXPECT_EQ(plan[k].repetition, static_cast<int>(k % 3));
    }
  }
  EXPECT_TRUE(plan_runs({}, 3, Mode::seq).empty());
  EXPECT_THROW(static_cast<void>(plan_runs(cases, 0, Mode::seq)), std::invalid_argument);
}

// Each form has its own plan: only the cases whose forms include the mode,
// with indices from 0 in each plan (architecture 15.3.5; DC9.1-2).
TEST(Plan, FiltersTheCasesByTheMode) {
  auto cases = keyed_cases({"masked", "unmasked", "both", "large-masked"});
  cases[0].forms = seq_and_kokkos;
  cases[1].forms = seq_only;
  cases[2].forms = seq_and_kokkos;
  cases[3].forms = kokkos_only;
  EXPECT_EQ(PlannedCase{}.forms, seq_and_kokkos);  // the default keeps K1 and cc unchanged

  const auto seq = plan_runs(cases, 2, Mode::seq);
  ASSERT_EQ(seq.size(), 6U);
  const std::array<const PlannedCase*, 3> seq_cases{cases.data(), &cases[1], &cases[2]};
  for (std::size_t k = 0; k < seq.size(); ++k) {
    EXPECT_EQ(seq[k].index, k);
    EXPECT_EQ(seq[k].the_case, seq_cases.at(k / 2));
    EXPECT_EQ(seq[k].repetition, static_cast<int>(k % 2));
  }

  const auto kokkos = plan_runs(cases, 2, Mode::kokkos);
  ASSERT_EQ(kokkos.size(), 6U);
  const std::array<const PlannedCase*, 3> kokkos_cases{cases.data(), &cases[2], &cases[3]};
  for (std::size_t k = 0; k < kokkos.size(); ++k) {
    EXPECT_EQ(kokkos[k].index, k);
    EXPECT_EQ(kokkos[k].the_case, kokkos_cases.at(k / 2));
  }

  // A form without a case gives an empty plan, not an error.
  auto unmasked = keyed_cases({"a"});
  unmasked[0].forms = seq_only;
  EXPECT_TRUE(plan_runs(unmasked, 3, Mode::kokkos).empty());
  EXPECT_THROW(static_cast<void>(plan_runs(cases, 1, Mode::all)), std::invalid_argument);
}

TEST(Plan, FormsIncludeTheMode) {
  EXPECT_TRUE(forms_include(seq_only, Mode::seq));
  EXPECT_FALSE(forms_include(seq_only, Mode::kokkos));
  EXPECT_FALSE(forms_include(kokkos_only, Mode::seq));
  EXPECT_TRUE(forms_include(kokkos_only, Mode::kokkos));
  EXPECT_TRUE(forms_include(seq_and_kokkos, Mode::seq));
  EXPECT_TRUE(forms_include(seq_and_kokkos, Mode::kokkos));
  EXPECT_FALSE(forms_include(seq_and_kokkos, Mode::all));
}

TEST(Plan, CaseKeySelectsAtSlash) {
  EXPECT_TRUE(case_key_selects("plus-times", "plus-times/none"));
  EXPECT_TRUE(case_key_selects("plus-times/none", "plus-times/none"));
  EXPECT_TRUE(case_key_selects("wide", "wide/min-second/random"));
  EXPECT_TRUE(case_key_selects("wide/min-second", "wide/min-second/random"));
  EXPECT_FALSE(case_key_selects("wide/min", "wide/min-second/random"));
  EXPECT_FALSE(case_key_selects("plus", "plus-times/none"));
  EXPECT_FALSE(case_key_selects("plus-times/none/x", "plus-times/none"));
}

TEST(Plan, SelectCases) {
  const auto all = keyed_cases({"plus-times/none", "plus-times/random", "min-second/none"});
  EXPECT_EQ(select_cases(all, std::nullopt).size(), 3U);
  const auto selected = select_cases(all, std::string("plus-times"));
  ASSERT_EQ(selected.size(), 2U);
  EXPECT_EQ(selected[1].key, "plus-times/random");
  EXPECT_EQ(select_cases(all, std::string("min-second/none")).size(), 1U);
  try {
    static_cast<void>(select_cases(all, std::string("wide")));
    FAIL() << "no UsageError";
  } catch (const UsageError& error) {
    EXPECT_STREQ(error.what(),
                 "--case 'wide' selects no case; the keys start with: plus-times, min-second");
  }
  EXPECT_THROW(static_cast<void>(select_cases({}, std::string("x"))), UsageError);
}

// --- Rows --------------------------------------------------------------

TEST(Rows, ColumnsOfAdr004) {
  EXPECT_EQ(common_columns().size(), 28U);
  EXPECT_EQ(common_columns().front(), "schema");
  EXPECT_EQ(common_columns().back(), "kernel_time_s");
  const auto columns = csv_columns(kernel_part);
  ASSERT_EQ(columns.size(), 32U);
  EXPECT_EQ(columns[28], "p_semiring");
  EXPECT_EQ(columns.back(), "extra");
  // The CSV writer accepts the header (names::is_column, no name two times).
  EXPECT_NO_THROW(static_cast<void>(csv_header_line(columns)));
  EXPECT_NO_THROW(static_cast<void>(csv_header_line(csv_columns(problem_part))));
}

TEST(Rows, SeqRowOfAKernelCase) {
  const PlannedCase the_case{"plus-times/random",
                             {CsvField{std::string("plus-times")}, CsvField{std::string("random")},
                              CsvField{std::string("graph")}},
                             std::nullopt};
  const PlannedRun run{4, &the_case, 1};
  RowContext row = seq_row();
  row.input =
      InputIdentity{GraphIdentity{"g.mtx", SourceKind::file, "", 0x0123456789abcdefULL}, 6, 12};
  row.seed = 7;
  RunOutcome outcome;
  outcome.time_s = 0.25;
  outcome.transfer_in_s = 1.0;  // a seq row has no transfer times (section 5)
  const auto fields = make_row(row, kernel_part, &run, outcome);
  ASSERT_EQ(fields.size(), csv_columns(kernel_part).size());
  EXPECT_EQ(field(fields, kernel_part, "schema"), "1");
  EXPECT_EQ(field(fields, kernel_part, "framework_version"), "0.1.0");
  EXPECT_EQ(field(fields, kernel_part, "framework_commit"), "unknown");
  EXPECT_EQ(field(fields, kernel_part, "part"), "spmv");
  EXPECT_EQ(field(fields, kernel_part, "variant"), "main");
  EXPECT_EQ(field(fields, kernel_part, "mode"), "seq");
  EXPECT_EQ(field(fields, kernel_part, "backend"), "none");
  EXPECT_EQ(field(fields, kernel_part, "threads"), "");
  EXPECT_EQ(field(fields, kernel_part, "device"), "");
  EXPECT_EQ(field(fields, kernel_part, "cpu"), "Some CPU");
  EXPECT_EQ(field(fields, kernel_part, "compiler"), "GNU 15.2.0");
  EXPECT_EQ(field(fields, kernel_part, "build_type"), "Debug");
  EXPECT_EQ(field(fields, kernel_part, "kokkos_version"), "5.2.2");
  EXPECT_EQ(field(fields, kernel_part, "graph"), "g.mtx");
  EXPECT_EQ(field(fields, kernel_part, "graph_source"), "file");
  EXPECT_EQ(field(fields, kernel_part, "graph_params"), "");
  EXPECT_EQ(field(fields, kernel_part, "graph_hash"), "0123456789abcdef");
  EXPECT_EQ(field(fields, kernel_part, "vertices"), "6");
  EXPECT_EQ(field(fields, kernel_part, "entries"), "12");
  EXPECT_EQ(field(fields, kernel_part, "seed"), "7");
  EXPECT_EQ(field(fields, kernel_part, "repetition"), "1");
  EXPECT_EQ(field(fields, kernel_part, "status"), "ok");
  EXPECT_EQ(field(fields, kernel_part, "failure"), "");
  EXPECT_EQ(field(fields, kernel_part, "message"), "");
  EXPECT_EQ(field(fields, kernel_part, "time_s"), "0.25");
  EXPECT_EQ(field(fields, kernel_part, "transfer_in_s"), "");
  EXPECT_EQ(field(fields, kernel_part, "transfer_out_s"), "");
  EXPECT_EQ(field(fields, kernel_part, "kernel_time_s"), "");
  EXPECT_EQ(field(fields, kernel_part, "p_semiring"), "plus-times");
  EXPECT_EQ(field(fields, kernel_part, "p_mask"), "random");
  EXPECT_EQ(field(fields, kernel_part, "p_input"), "graph");
  EXPECT_EQ(field(fields, kernel_part, "extra"), "");
  // The CSV writer accepts the row.
  std::ostringstream out;
  CsvStreamWriter writer(out, "out", csv_columns(kernel_part), CsvHeader::omit);
  EXPECT_NO_THROW(writer.write_row(fields));
}

TEST(Rows, KokkosRowOfAProblem) {
  const PlannedCase the_case{"graph", {}, std::nullopt};
  const PlannedRun run{0, &the_case, 0};
  RowContext row = seq_row();
  row.part = "fastsv";
  row.mode = Mode::kokkos;
  row.backend = Backend::openmp;
  row.threads = 4;
  row.input = InputIdentity{
      GraphIdentity{"cliques", SourceKind::generator, "count=3,size=4,isolated=2", 7}, 14, 36};
  RunOutcome outcome;
  outcome.status = Status::fail;
  outcome.failure = Failure::wrong_result;
  outcome.message = "CC.2: the edge (4, 9) joins the labels 4 and 2";
  outcome.time_s = 1.5;
  outcome.transfer_in_s = 0.5;
  outcome.transfer_out_s = 0.125;
  outcome.kernel_time_s = 1.0;
  outcome.measures = {CsvField{std::int64_t{3}}, CsvField{std::int64_t{2}}, CsvField{}};
  outcome.extra = {{"hooks", "5"}, {"t_init_s", "0.5"}};
  const auto fields = make_row(row, problem_part, &run, outcome);
  ASSERT_EQ(fields.size(), csv_columns(problem_part).size());
  EXPECT_EQ(field(fields, problem_part, "mode"), "kokkos");
  EXPECT_EQ(field(fields, problem_part, "backend"), "OpenMP");
  EXPECT_EQ(field(fields, problem_part, "threads"), "4");
  EXPECT_EQ(field(fields, problem_part, "graph"), "cliques");
  EXPECT_EQ(field(fields, problem_part, "graph_source"), "generator");
  EXPECT_EQ(field(fields, problem_part, "graph_params"), "\"count=3,size=4,isolated=2\"");
  EXPECT_EQ(field(fields, problem_part, "graph_hash"), "0000000000000007");
  EXPECT_EQ(field(fields, problem_part, "status"), "fail");
  EXPECT_EQ(field(fields, problem_part, "failure"), "wrong_result");
  EXPECT_EQ(field(fields, problem_part, "message"),
            "\"CC.2: the edge (4, 9) joins the labels 4 and 2\"");
  EXPECT_EQ(field(fields, problem_part, "transfer_in_s"), "0.5");
  EXPECT_EQ(field(fields, problem_part, "transfer_out_s"), "0.125");
  EXPECT_EQ(field(fields, problem_part, "kernel_time_s"), "1");
  EXPECT_EQ(field(fields, problem_part, "c_kernel_calls"), "3");
  EXPECT_EQ(field(fields, problem_part, "c_rounds"), "2");
  EXPECT_EQ(field(fields, problem_part, "q_components"), "");
  EXPECT_EQ(field(fields, problem_part, "extra"), "hooks=5;t_init_s=0.5");
}

TEST(Rows, GraphColumnsOrderOfSources) {
  const PlannedCase small{"wide/plus-times/none",
                          {CsvField{std::string("plus-times")}, CsvField{std::string("none")},
                           CsvField{std::string("small")}},
                          GraphIdentity{"wide.mtx", SourceKind::file, "", 0}};
  const PlannedRun run{0, &small, 0};
  RowContext row = seq_row();
  row.input = InputIdentity{GraphIdentity{"options.mtx", SourceKind::file, "", 0}, std::nullopt,
                            std::nullopt};
  RunOutcome outcome;
  // 1. A small case in the supervisor: the matrix of the case, no hash and
  // no counts (13.7).
  auto fields = make_row(row, kernel_part, &run, outcome);
  EXPECT_EQ(field(fields, kernel_part, "graph"), "wide.mtx");
  EXPECT_EQ(field(fields, kernel_part, "graph_source"), "file");
  EXPECT_EQ(field(fields, kernel_part, "graph_hash"), "");
  EXPECT_EQ(field(fields, kernel_part, "vertices"), "");
  // 2. A small case in the worker: the outcome names its matrix with the
  // hash and the counts (13.22).
  outcome.input = InputIdentity{GraphIdentity{"wide.mtx", SourceKind::file, "", 0xabcULL}, 3, 5};
  fields = make_row(row, kernel_part, &run, outcome);
  EXPECT_EQ(field(fields, kernel_part, "graph_hash"), "0000000000000abc");
  EXPECT_EQ(field(fields, kernel_part, "vertices"), "3");
  EXPECT_EQ(field(fields, kernel_part, "entries"), "5");
  // 3. Without a case input: the row input (identity or options).
  const PlannedCase graph_case{"plus-times/none",
                               {CsvField{std::string("plus-times")}, CsvField{std::string("none")},
                                CsvField{std::string("graph")}},
                               std::nullopt};
  const PlannedRun graph_run{0, &graph_case, 0};
  fields = make_row(row, kernel_part, &graph_run, RunOutcome{});
  EXPECT_EQ(field(fields, kernel_part, "graph"), "options.mtx");
  // 4. Nothing: six empty fields.
  row.input.reset();
  fields = make_row(row, kernel_part, &graph_run, RunOutcome{});
  for (const char* name :
       {"graph", "graph_source", "graph_params", "graph_hash", "vertices", "entries"}) {
    EXPECT_EQ(field(fields, kernel_part, name), "") << name;
  }
}

TEST(Rows, PlannedIdentityFromOptions) {
  EXPECT_FALSE(planned_identity(std::nullopt).has_value());
  const auto file =
      planned_identity(GraphSource{std::filesystem::path("/home/x/roadNet-CA.csrbin")});
  ASSERT_TRUE(file.has_value());
  const InputIdentity& file_id = testing::value_of(file);
  EXPECT_EQ(file_id.graph.name, "roadNet-CA.csrbin");
  EXPECT_EQ(file_id.graph.source, SourceKind::file);
  EXPECT_EQ(file_id.graph.hash, 0U);
  EXPECT_FALSE(file_id.vertices.has_value());
  const auto generated = planned_identity(GraphSource{parse_generator_spec("path:n=5")});
  ASSERT_TRUE(generated.has_value());
  const InputIdentity& generated_id = testing::value_of(generated);
  EXPECT_EQ(generated_id.graph.name, "path");
  EXPECT_EQ(generated_id.graph.source, SourceKind::generator);
  EXPECT_EQ(generated_id.graph.params, canonical_params(parse_generator_spec("path:n=5")));
}

TEST(Rows, SupervisorRowWithoutRunOrMeasures) {
  const RowContext row = seq_row();
  RunOutcome outcome;
  outcome.status = Status::fail;
  outcome.failure = Failure::crash;
  outcome.message = "the worker ended with signal 11 (SIGSEGV) in this run";
  const auto fields = make_row(row, problem_part, nullptr, outcome);
  ASSERT_EQ(fields.size(), csv_columns(problem_part).size());
  EXPECT_EQ(field(fields, problem_part, "repetition"), "");
  EXPECT_EQ(field(fields, problem_part, "failure"), "crash");
  EXPECT_EQ(field(fields, problem_part, "c_kernel_calls"), "");
  EXPECT_EQ(field(fields, problem_part, "time_s"), "");
}

TEST(Rows, MessageCutAtUtf8Boundary) {
  EXPECT_EQ(cut_message("short"), "short");
  const std::string ascii(2000, 'a');
  EXPECT_EQ(cut_message(ascii).size(), 1024U);
  // "é" is two bytes. A cut at 1024 would split the sequence at 1023/1024.
  std::string text(1023, 'a');
  text += "\xc3\xa9";
  text += "tail";
  EXPECT_EQ(cut_message(text), std::string(1023, 'a'));
  RunOutcome outcome;
  outcome.message = ascii;
  const PlannedCase the_case{"graph", {}, std::nullopt};
  const PlannedRun run{0, &the_case, 0};
  const auto fields = make_row(seq_row(), problem_part, &run, outcome);
  EXPECT_EQ(field(fields, problem_part, "message").size(), 1024U);
}

TEST(Rows, RefusesWrongShapes) {
  const PlannedCase the_case{"graph", {}, std::nullopt};
  const PlannedRun run{0, &the_case, 0};
  RunOutcome outcome;
  outcome.measures = {CsvField{std::int64_t{1}}};
  EXPECT_THROW(static_cast<void>(make_row(seq_row(), problem_part, &run, outcome)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_row(seq_row(), kernel_part, &run, RunOutcome{})),
               std::invalid_argument);
  constexpr std::array<std::string_view, 1> no_extra{"c_rounds"};
  const PartInfo broken{"x", no_extra, false, &no_cases};
  EXPECT_THROW(static_cast<void>(make_row(seq_row(), broken, &run, RunOutcome{})),
               std::invalid_argument);
  RowContext all = seq_row();
  all.mode = Mode::all;
  EXPECT_THROW(static_cast<void>(make_row(all, problem_part, &run, RunOutcome{})),
               std::invalid_argument);
  RowContext automatic = seq_row();
  automatic.mode = Mode::kokkos;
  EXPECT_THROW(static_cast<void>(make_row(automatic, problem_part, &run, RunOutcome{})),
               std::invalid_argument);
}

TEST(Rows, StopKindNames) {
  EXPECT_EQ(stop_kind_name(StopKind::input), "input");
  EXPECT_EQ(stop_kind_name(StopKind::environment), "environment");
}

// --- Driver loop -------------------------------------------------------

class FakeSink final : public RunSink {
 public:
  void identity(const InputIdentity& /*id*/, std::optional<int> /*threads*/,
                std::string_view /*device*/) override {
    events.emplace_back("identity");
  }
  void begin(std::size_t run) override { events.push_back("begin " + std::to_string(run)); }
  void row(std::size_t run, std::span<const CsvField> fields) override {
    events.push_back("row " + std::to_string(run));
    rows.emplace_back(fields.begin(), fields.end());
  }
  void warning(std::string_view message) override {
    events.push_back("warn " + std::string(message));
  }
  void error(std::string_view message) override {
    events.push_back("fail " + std::string(message));
  }
  void stop(StopKind kind, std::string_view message) override {
    events.push_back("stop " + std::string(stop_kind_name(kind)) + " " + std::string(message));
  }
  void end() override { events.emplace_back("end"); }

  std::vector<std::string> events;
  std::vector<std::vector<CsvField>> rows;
};

class NoGraphs final : public GraphReader {
 public:
  [[nodiscard]] LoadedGraph read(const GraphRequest& /*request*/) const override {
    throw std::logic_error("no graph in this test");
  }
};

class NoReferences final : public ReferenceDataReader {
 public:
  [[nodiscard]] ReferenceData read(const std::filesystem::path& /*file*/,
                                   std::uint64_t /*hash*/) const override {
    throw std::logic_error("no reference data in this test");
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
      const std::filesystem::path& /*file*/) override {
    throw std::logic_error("no result files in this test");
  }
  void commit(const std::filesystem::path& /*file*/) override {}
  void discard(const std::filesystem::path& /*file*/) noexcept override {}
};

struct Fixture {
  RunOptions options;
  NoGraphs graphs;
  NoReferences references;
  testing::MemoryOpener files;
  testing::FakeClock clock;
  std::ostringstream err;
  Log log{err};
  FakeSink sink;
  RowContext row = seq_row();
  NoResultFiles result_files;
  std::filesystem::path cases_dir = "cases";
  std::optional<KokkosSession> session;

  WorkerContext context() {
    return WorkerContext{options, problem_part, "main", graphs,       references, files,  clock,
                         log,     sink,         row,    result_files, cases_dir,  session};
  }
};

TEST(Driver, RunPlanBeginThenRowForEachRun) {
  Fixture fixture;
  WorkerContext context = fixture.context();
  const auto cases = keyed_cases({"graph"});
  const auto plan = plan_runs(cases, 3, Mode::seq);
  int calls = 0;
  run_plan(context, plan, [&calls](const PlannedRun& run) {
    ++calls;
    RunOutcome outcome;
    outcome.time_s = 0.5 * run.repetition;
    return outcome;
  });
  EXPECT_EQ(calls, 3);
  EXPECT_EQ(fixture.sink.events,
            (std::vector<std::string>{"begin 0", "row 0", "begin 1", "row 1", "begin 2", "row 2"}));
  ASSERT_EQ(fixture.sink.rows.size(), 3U);
  EXPECT_EQ(field(fixture.sink.rows[2], problem_part, "repetition"), "2");
  EXPECT_EQ(field(fixture.sink.rows[2], problem_part, "time_s"), "1");
}

TEST(Driver, ThrowingCheckGivesExceptionWithPhase) {
  Fixture fixture;
  WorkerContext context = fixture.context();
  const auto cases = keyed_cases({"graph"});
  const auto plan = plan_runs(cases, 2, Mode::seq);
  run_plan(context, plan, [](const PlannedRun& run) {
    RunOutcome outcome;
    if (!run_phase(outcome, Phase::inputs, [] {})) {
      return outcome;
    }
    if (!call_variant(outcome, [] {})) {
      return outcome;
    }
    if (run.repetition == 1 &&
        !run_phase(outcome, Phase::check, [] { throw std::runtime_error("label table full"); })) {
      return outcome;
    }
    return outcome;
  });
  ASSERT_EQ(fixture.sink.rows.size(), 2U);
  EXPECT_EQ(field(fixture.sink.rows[0], problem_part, "status"), "ok");
  EXPECT_EQ(field(fixture.sink.rows[1], problem_part, "status"), "fail");
  EXPECT_EQ(field(fixture.sink.rows[1], problem_part, "failure"), "exception");
  EXPECT_EQ(field(fixture.sink.rows[1], problem_part, "message"),
            "check stopped: label table full");
}

TEST(Driver, VariantExceptions) {
  RunOutcome standard;
  EXPECT_FALSE(call_variant(standard, [] { throw std::out_of_range("index 7"); }));
  EXPECT_EQ(standard.status, Status::fail);
  EXPECT_EQ(standard.failure, Failure::exception);
  EXPECT_EQ(standard.message, "index 7");
  RunOutcome foreign;
  EXPECT_FALSE(call_variant(foreign, [] { throw 42; }));
  EXPECT_EQ(foreign.failure, Failure::exception);
  EXPECT_EQ(foreign.message, "the variant threw an exception that is not a std::exception");
  RunOutcome fine;
  EXPECT_TRUE(call_variant(fine, [] {}));
  EXPECT_EQ(fine.status, Status::ok);
  RunOutcome transfer;
  EXPECT_FALSE(run_phase(transfer, Phase::transfer, [] { throw std::bad_alloc(); }));
  EXPECT_EQ(transfer.message.rfind("transfer stopped: ", 0), 0U);
}

TEST(Driver, PhaseNames) {
  EXPECT_EQ(phase_name(Phase::inputs), "inputs");
  EXPECT_EQ(phase_name(Phase::transfer), "transfer");
  EXPECT_EQ(phase_name(Phase::check), "check");
}

}  // namespace
}  // namespace sagmal
