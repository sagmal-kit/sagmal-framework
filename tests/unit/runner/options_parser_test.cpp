// Unit tests of the runner option parser (docs/plan.md, step 6, D17 and D18;
// docs/architecture.md, 13.6, 13.22 and 13.23).

#include "runner/options_parser.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/weights.hpp"
#include "support/optional_value.hpp"
#include "support/seeds.hpp"

namespace {

using sagmal::RunOptions;
using sagmal::runner::Action;
using sagmal::runner::CommandLine;

CommandLine parse(const std::vector<std::string>& args) {
  const std::vector<std::string_view> views(args.begin(), args.end());
  return sagmal::runner::parse_command_line(views);
}

std::vector<std::string> with_base(std::vector<std::string> extra) {
  std::vector<std::string> args{"--part", "spmv", "--graph", "g.mtx"};
  args.insert(args.end(), extra.begin(), extra.end());
  return args;
}

TEST(Options, MinimalRunUsesDefaults) {
  const CommandLine line = parse(with_base({}));
  EXPECT_EQ(line.action, Action::run);
  const RunOptions& options = line.options;
  EXPECT_EQ(options.part, "spmv");
  EXPECT_TRUE(options.variants.empty());
  EXPECT_EQ(options.mode, sagmal::defaults::mode);
  EXPECT_EQ(options.backend, sagmal::defaults::backend);
  EXPECT_FALSE(options.threads.has_value());
  ASSERT_TRUE(options.graph.has_value());
  EXPECT_EQ(sagmal::testing::value_of(options.graph).kind, sagmal::SourceKind::file);
  EXPECT_EQ(sagmal::testing::value_of(options.graph).file, std::filesystem::path("g.mtx"));
  EXPECT_FALSE(options.reference.has_value());
  EXPECT_FALSE(options.case_key.has_value());
  EXPECT_TRUE(options.params.empty());
  EXPECT_EQ(options.repetitions, sagmal::defaults::repetitions);
  EXPECT_EQ(options.seed, sagmal::defaults::seed);
  EXPECT_EQ(options.timeout_s, sagmal::defaults::timeout_s);
  EXPECT_FALSE(options.csv.has_value());
  EXPECT_FALSE(options.result_dir.has_value());
  EXPECT_FALSE(options.worker);
  EXPECT_FALSE(options.channel.has_value());
  EXPECT_EQ(sagmal::runner::to_arguments(options),
            (std::vector<std::string>{"--part=spmv", "--graph=g.mtx"}));
}

TEST(Options, DefaultsFrozen) {
  // The reference data of the suite depends on these values.
  EXPECT_EQ(sagmal::defaults::seed, 1U);
  EXPECT_EQ(sagmal::seed_weight_bits, 10);
}

struct BothForms {
  std::string name;
  std::string option;
  std::string value;
};

// Short test names in the list of the tests.
void PrintTo(const BothForms& param, std::ostream* out) { *out << param.name; }

class OptionsForms : public ::testing::TestWithParam<BothForms> {};

TEST_P(OptionsForms, EachOptionBothForms) {
  const BothForms& param = GetParam();
  std::vector<std::string> two;
  std::vector<std::string> one;
  if (param.option != "part") {
    two.insert(two.end(), {"--part", "spmv"});
    one.emplace_back("--part=spmv");
  }
  if (param.option != "graph" && param.option != "generator") {
    two.insert(two.end(), {"--graph", "g.mtx"});
    one.emplace_back("--graph=g.mtx");
  }
  two.insert(two.end(), {"--" + param.option, param.value});
  one.push_back("--" + param.option + "=" + param.value);
  const CommandLine a = parse(two);
  const CommandLine b = parse(one);
  EXPECT_EQ(a.options, b.options);
  EXPECT_NE(a.options, parse(with_base({})).options);
}

INSTANTIATE_TEST_SUITE_P(
    Options, OptionsForms,
    ::testing::Values(
        BothForms{"part", "part", "cc"}, BothForms{"variant", "variant", "a,b"},
        BothForms{"mode", "mode", "seq"}, BothForms{"backend", "backend", "OpenMP"},
        BothForms{"threads", "threads", "8"}, BothForms{"graph", "graph", "other.csrbin"},
        BothForms{"generator", "generator", "path:n=4"},
        BothForms{"reference", "reference", "r.ref"}, BothForms{"case_key", "case", "k1"},
        BothForms{"param", "param", "alpha=0.85"}, BothForms{"repetitions", "repetitions", "5"},
        BothForms{"seed", "seed", "18446744073709551615"}, BothForms{"timeout", "timeout", "1.5"},
        BothForms{"csv", "csv", "out.csv"}, BothForms{"result_dir", "result-dir", "out"}),
    [](const auto& test_case) { return test_case.param.name; });

TEST(Options, HelpAndVersionWinFirstDecides) {
  EXPECT_EQ(parse({"--help"}).action, Action::help);
  EXPECT_EQ(parse({"--version"}).action, Action::version);
  EXPECT_EQ(parse({"--list"}).action, Action::list);
  EXPECT_EQ(parse({"--bogus", "--list", "--help"}).action, Action::list);
  EXPECT_EQ(parse({"--bogus", "x", "--version", "--help"}).action, Action::version);
  EXPECT_EQ(parse({"--help", "--version"}).action, Action::help);
  EXPECT_EQ(parse(with_base({"--seed", "abc", "--help"})).action, Action::help);
}

TEST(Options, VariantList) {
  const CommandLine line = parse(with_base({"--variant", "csr_seq,csr-2,x"}));
  EXPECT_EQ(line.options.variants, (std::vector<std::string>{"csr_seq", "csr-2", "x"}));
}

TEST(Options, ParamsRepeatInOrder) {
  const CommandLine line = parse(with_base({"--param", "z=1", "--param=a=x=y", "--param", "m=2"}));
  const std::vector<std::pair<std::string, std::string>> expected{
      {"z", "1"}, {"a", "x=y"}, {"m", "2"}};
  EXPECT_EQ(line.options.params, expected);
}

TEST(Options, WorkerValid) {
  const CommandLine line = parse(with_base({"--worker", "--variant", "a", "--mode", "kokkos"}));
  EXPECT_TRUE(line.options.worker);
  EXPECT_EQ(line.options.mode, sagmal::Mode::kokkos);
  EXPECT_FALSE(line.options.channel.has_value());
}

TEST(Options, WorkerWithChannel) {
  const CommandLine line =
      parse(with_base({"--worker", "--variant", "a", "--mode", "seq", "--channel", "3"}));
  EXPECT_EQ(line.options.channel, 3);
  EXPECT_EQ(
      parse(with_base({"--worker", "--variant=a", "--mode=seq", "--channel=1023"})).options.channel,
      1023);
  const auto args = sagmal::runner::to_arguments(line.options);
  EXPECT_EQ(args.back(), "--channel=3");
}

TEST(Options, NoGraphRunsTheSmallCases) {
  // A kernel without --graph and --generator runs its small cases
  // (docs/architecture.md, 13.22). The supervisor checks the part.
  const CommandLine line = parse({"--part", "spmv"});
  EXPECT_FALSE(line.options.graph.has_value());
  EXPECT_EQ(sagmal::runner::to_arguments(line.options), (std::vector<std::string>{"--part=spmv"}));
  EXPECT_EQ(parse({"--part", "spmv", "--case", "wide"}).options.case_key, "wide");
}

TEST(Options, ResultDir) {
  const CommandLine line = parse(with_base({"--result-dir", "/some/folder/out"}));
  EXPECT_EQ(line.options.result_dir, std::filesystem::path("/some/folder/out"));
  const auto args = sagmal::runner::to_arguments(line.options);
  EXPECT_NE(std::find(args.begin(), args.end(), "--result-dir=/some/folder/out"), args.end());
}

struct Rejected {
  std::string name;
  std::vector<std::string> args;
};

void PrintTo(const Rejected& param, std::ostream* out) { *out << param.name; }

class OptionsRejects : public ::testing::TestWithParam<Rejected> {};

TEST_P(OptionsRejects, Rejects) {
  EXPECT_THROW(static_cast<void>(parse(GetParam().args)), sagmal::UsageError);
}

INSTANTIATE_TEST_SUITE_P(
    Options, OptionsRejects,
    ::testing::Values(
        Rejected{"unknown_option", with_base({"--bogus", "1"})},
        Rejected{"missing_value", with_base({"--seed"})},
        Rejected{"value_starts_with_dashes", with_base({"--csv", "--x"})},
        Rejected{"empty_value", with_base({"--csv="})},
        Rejected{"empty_value_two_words", with_base({"--csv", ""})},
        Rejected{"flag_with_value", with_base({"--worker=1"})},
        Rejected{"repeated_option", with_base({"--seed", "2", "--seed", "3"})},
        Rejected{"positional_argument", with_base({"extra"})},
        Rejected{"single_dash", with_base({"-s"})}, Rejected{"no_part", {"--graph", "g.mtx"}},
        Rejected{"bad_part", {"--part", "Spmv", "--graph", "g.mtx"}},
        Rejected{"both_graph_sources", with_base({"--generator", "path:n=3"})},
        Rejected{"seed_without_graph", {"--part", "spmv", "--seed", "1"}},
        Rejected{"reference_without_graph", {"--part", "spmv", "--reference", "r.ref"}},
        Rejected{"channel_without_worker", with_base({"--channel", "3"})},
        Rejected{"channel_too_small",
                 with_base({"--worker", "--variant", "a", "--mode", "seq", "--channel", "2"})},
        Rejected{"channel_too_large",
                 with_base({"--worker", "--variant", "a", "--mode", "seq", "--channel", "1024"})},
        Rejected{"channel_text",
                 with_base({"--worker", "--variant", "a", "--mode", "seq", "--channel", "x"})},
        Rejected{"list_with_value", with_base({"--list=1"})},
        Rejected{"result_dir_empty", with_base({"--result-dir="})},
        Rejected{"bad_mode", with_base({"--mode", "fast"})},
        Rejected{"bad_backend", with_base({"--backend", "HIP"})},
        Rejected{"lower_case_backend", with_base({"--backend", "openmp"})},
        Rejected{"threads_zero", with_base({"--threads", "0"})},
        Rejected{"threads_negative", with_base({"--threads", "-1"})},
        Rejected{"threads_text", with_base({"--threads", "abc"})},
        Rejected{"threads_too_many", with_base({"--threads", "4097"})},
        Rejected{"seed_negative", with_base({"--seed", "-1"})},
        Rejected{"seed_text", with_base({"--seed", "abc"})},
        Rejected{"seed_too_large", with_base({"--seed", "18446744073709551616"})},
        Rejected{"repetitions_zero", with_base({"--repetitions", "0"})},
        Rejected{"repetitions_too_many", with_base({"--repetitions", "1001"})},
        Rejected{"timeout_zero", with_base({"--timeout", "0"})},
        Rejected{"timeout_negative", with_base({"--timeout", "-1"})},
        Rejected{"timeout_nan", with_base({"--timeout", "nan"})},
        Rejected{"timeout_too_long", with_base({"--timeout", "86401"})},
        Rejected{"variant_empty_name", with_base({"--variant", "a,,b"})},
        Rejected{"variant_repeated", with_base({"--variant", "a,a"})},
        Rejected{"param_without_equal", with_base({"--param", "alpha"})},
        Rejected{"param_empty_value", with_base({"--param", "alpha="})},
        Rejected{"param_blank_value", with_base({"--param", "alpha=a b"})},
        Rejected{"param_bad_name", with_base({"--param", "Alpha=1"})},
        Rejected{"param_two_times", with_base({"--param", "a=1", "--param", "a=2"})},
        Rejected{"bad_case", with_base({"--case", "a b"})},
        Rejected{"extension_txt", {"--part", "spmv", "--graph", "g.txt"}},
        Rejected{"extension_gz", {"--part", "spmv", "--graph", "g.mtx.gz"}},
        Rejected{"bad_generator", {"--part", "spmv", "--generator", "tree:n=3"}},
        Rejected{"worker_two_variants",
                 with_base({"--worker", "--variant", "a,b", "--mode", "seq"})},
        Rejected{"worker_mode_all", with_base({"--worker", "--variant", "a"})}),
    [](const auto& test_case) { return test_case.param.name; });

TEST(Options, CombinationMessages) {
  try {
    static_cast<void>(parse({"--part", "spmv", "--seed", "7"}));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    EXPECT_STREQ(error.what(),
                 "--seed needs --graph or --generator; the small cases have fixed inputs");
  }
  try {
    static_cast<void>(parse(with_base({"--generator", "path:n=3"})));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    EXPECT_STREQ(error.what(), "give at most one of --graph and --generator");
  }
  try {
    static_cast<void>(parse(with_base({"--channel", "3"})));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    EXPECT_STREQ(error.what(), "--channel is an internal option of --worker");
  }
}

TEST(Options, MessagesNameTheOption) {
  try {
    static_cast<void>(parse(with_base({"--threads", "4097"})));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    EXPECT_STREQ(error.what(), "--threads: '4097' is not valid; use an integer in 1..4096");
  }
  try {
    static_cast<void>(parse({"--part", "spmv", "--graph", "/some/folder/g.gz"}));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    const std::string text = error.what();
    EXPECT_NE(text.find("g.gz"), std::string::npos);
    EXPECT_EQ(text.find("/some/folder"), std::string::npos);
  }
}

TEST(Options, ArgumentWithFolderShownWithoutFolder) {
  try {
    static_cast<void>(parse(with_base({"/home/user/g.mtx"})));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    EXPECT_STREQ(error.what(), "unexpected argument 'g.mtx'; options start with '--'");
  }
  try {
    static_cast<void>(parse(with_base({"--home/user/x", "1"})));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    EXPECT_STREQ(error.what(), "unknown option 'x'");
  }
  try {
    static_cast<void>(parse(with_base({"extra"})));
    FAIL() << "no UsageError";
  } catch (const sagmal::UsageError& error) {
    EXPECT_STREQ(error.what(), "unexpected argument 'extra'; options start with '--'");
  }
}

std::string random_name(sagmal::Rng& rng, std::string_view first, std::string_view rest) {
  std::string name(1, first[rng.below(first.size())]);
  const std::uint64_t length = rng.below(6);
  for (std::uint64_t i = 0; i < length; ++i) {
    name.push_back(rest[rng.below(rest.size())]);
  }
  return name;
}

RunOptions random_options(sagmal::Rng& rng) {
  constexpr std::string_view lower = "abcdefghijklmnopqrstuvwxyz";
  constexpr std::string_view lower_digits = "abcdefghijklmnopqrstuvwxyz0123456789_";
  RunOptions options;
  options.part = random_name(rng, lower, "abc0123-");
  const std::uint64_t variant_count = rng.below(3);
  for (std::uint64_t i = 0; i < variant_count; ++i) {
    options.variants.push_back(random_name(rng, lower, lower_digits) + std::to_string(i));
  }
  options.mode = static_cast<sagmal::Mode>(rng.below(3));
  options.backend = static_cast<sagmal::Backend>(rng.below(4));
  if (rng.below(2) == 1) {
    options.threads = static_cast<int>(1 + rng.below(4096));
  }
  const std::uint64_t source = rng.below(3);
  if (source == 1) {
    options.graph = std::filesystem::path(random_name(rng, lower, lower_digits) +
                                          (rng.below(2) == 1 ? ".mtx" : ".csrbin"));
  } else if (source == 2) {
    options.graph = sagmal::parse_generator_spec("cycle:n=" + std::to_string(3 + rng.below(50)));
  }
  if (options.graph.has_value() && rng.below(2) == 1) {
    options.reference = std::filesystem::path("dir") / (random_name(rng, lower, lower) + ".ref");
  }
  if (rng.below(2) == 1) {
    options.case_key = random_name(rng, "AB0", "a:=/+-.");
  }
  const std::uint64_t param_count = rng.below(3);
  for (std::uint64_t i = 0; i < param_count; ++i) {
    options.params.emplace_back("p" + std::to_string(i), random_name(rng, "x1.", "=,;0"));
  }
  options.repetitions = static_cast<int>(1 + rng.below(1000));
  if (options.graph.has_value()) {
    options.seed = rng.next();
  }
  options.timeout_s = static_cast<double>(1 + rng.below(86400)) / 7.0;
  if (rng.below(2) == 1) {
    options.csv = std::filesystem::path(random_name(rng, lower, lower) + ".csv");
  }
  if (rng.below(2) == 1) {
    options.result_dir = std::filesystem::path("results") / random_name(rng, lower, lower_digits);
  }
  if (options.variants.size() == 1 && options.mode != sagmal::Mode::all) {
    options.worker = rng.below(2) == 1;
    if (options.worker && rng.below(2) == 1) {
      options.channel = static_cast<int>(3 + rng.below(1021));
    }
  }
  return options;
}

TEST(Options, PropertyToArgumentsRoundTrip) {
  for (const std::uint64_t seed : sagmal::testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    sagmal::Rng rng(seed);
    for (int round = 0; round < 40; ++round) {
      const RunOptions options = random_options(rng);
      const CommandLine line = parse(sagmal::runner::to_arguments(options));
      EXPECT_EQ(line.action, Action::run);
      EXPECT_EQ(line.options, options);
    }
  }
}

TEST(Options, HelpListsEveryOptionDefaultAndGenerator) {
  const std::string help = sagmal::runner::help_text();
  for (const char* option :
       {"--part",        "--variant",   "--mode",      "--backend", "--threads",
        "--graph",       "--generator", "--reference", "--case",    "--param",
        "--repetitions", "--seed",      "--timeout",   "--csv",     "--result-dir",
        "--worker",      "--channel",   "--help",      "--version", "--list"}) {
    EXPECT_NE(help.find(option), std::string::npos) << option;
  }
  EXPECT_NE(help.find("Default: 3."), std::string::npos);
  EXPECT_NE(help.find("Default: 1."), std::string::npos);
  EXPECT_NE(help.find("Default: 600."), std::string::npos);
  EXPECT_NE(help.find("Default: all."), std::string::npos);
  EXPECT_NE(help.find("Default: auto."), std::string::npos);
  EXPECT_LT(help.find("Debugging:"), help.find("--worker"));
  EXPECT_LT(help.find("Debugging:"), help.find("--channel"));
  EXPECT_GT(help.find("Debugging:"), help.find("--list"));
  EXPECT_NE(help.find("Usage: <runner> --part <name> [--graph <file> | --generator <spec>]"),
            std::string::npos);
  for (const sagmal::GeneratorInfo& info : sagmal::generator_list()) {
    EXPECT_NE(help.find("  " + std::string(info.name) + ": "), std::string::npos) << info.name;
  }
}

}  // namespace
