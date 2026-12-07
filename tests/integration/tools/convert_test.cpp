// The converter sagmal_convert as a process (docs/plan.md, step 8, DC8-5;
// rules/layer-2/cli.md).

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "sagmal/core/internal/csrbin.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "support/process.hpp"
#include "support/temp_dir.hpp"
#include "support/test_data.hpp"

namespace {

namespace fs = std::filesystem;
using sagmal::testing::ProcessResult;
using sagmal::testing::TempDir;

class ConvertTest : public ::testing::Test {
 protected:
  ProcessResult run(const std::vector<std::string>& args) {
    return sagmal::testing::run_program(SAGMAL_CONVERT, args, dir.path());
  }
  [[nodiscard]] fs::path output() const { return dir.path() / "out.csrbin"; }
  [[nodiscard]] sagmal::CsrbinContent read_output() const {
    std::ifstream in(output(), std::ios::binary);
    return sagmal::read_csrbin(in, "out.csrbin", sagmal::ValueCheck::finite);
  }

  TempDir dir;
};

TEST_F(ConvertTest, KeepsTheFirstOfTwoEqualComponents) {
  const fs::path input = sagmal::testing::test_data_dir() / "graphs" / "two_triangles.mtx";
  const ProcessResult r = run({input.string(), output().string()});
  ASSERT_EQ(r.code, 0) << r.err;
  EXPECT_NE(r.err.find("[INFO] graph 'two_triangles.mtx': 2 connected components; the largest "
                       "has 3 of 6 vertices; 6 entries removed"),
            std::string::npos)
      << r.err;
  EXPECT_NE(r.err.find("[OK] wrote out.csrbin: 3 vertices, 6 entries"), std::string::npos) << r.err;
  const sagmal::CsrbinContent content = read_output();
  EXPECT_EQ(content.form.structure.rows(), 3);
  EXPECT_EQ(content.form.structure.entries(), 6);
  EXPECT_TRUE(content.symmetric);
  EXPECT_TRUE(content.form.values.empty());
  EXPECT_FALSE(fs::exists(dir.path() / "out.csrbin.part"));
}

TEST_F(ConvertTest, GeneralFileBecomesUndirectedWithWarnings) {
  const fs::path input = sagmal::testing::test_data_dir() / "graphs" / "weighted_general.mtx";
  const ProcessResult r = run({input.string(), output().string()});
  ASSERT_EQ(r.code, 0) << r.err;
  EXPECT_NE(r.err.find("self-loops removed"), std::string::npos) << r.err;
  EXPECT_NE(r.err.find("graph made symmetric"), std::string::npos) << r.err;
  EXPECT_TRUE(read_output().symmetric);
}

TEST_F(ConvertTest, ValuesStayWithTheOption) {
  const fs::path input = sagmal::testing::test_data_dir() / "graphs" / "integer_symmetric.mtx";
  const ProcessResult r = run({"--values", input.string(), output().string()});
  ASSERT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(read_output().form.values, (std::vector<double>{1, 1, 2, 2, 3, 3}));
}

TEST_F(ConvertTest, ValueOutsideTheWeightRuleFailsOnlyWithTheOption) {
  const fs::path input = sagmal::testing::test_data_dir() / "graphs" / "negative_weight.mtx";
  const ProcessResult with = run({"--values", input.string(), output().string()});
  EXPECT_EQ(with.code, 1) << with.err;
  EXPECT_NE(with.err.find("[FAIL]"), std::string::npos) << with.err;
  EXPECT_FALSE(fs::exists(output()));
  const ProcessResult without = run({input.string(), output().string()});
  EXPECT_EQ(without.code, 0) << without.err;
}

TEST_F(ConvertTest, MissingInputFails) {
  const ProcessResult r = run({(dir.path() / "absent.mtx").string(), output().string()});
  EXPECT_EQ(r.code, 1) << r.err;
  EXPECT_NE(r.err.find("[FAIL] absent.mtx"), std::string::npos) << r.err;
  EXPECT_FALSE(fs::exists(output()));
}

TEST_F(ConvertTest, WrongUseGivesExitCodeTwo) {
  EXPECT_EQ(run({}).code, 2);
  EXPECT_EQ(run({"in.mtx"}).code, 2);
  EXPECT_EQ(run({"in.mtx", "out.mtx"}).code, 2);
  const ProcessResult r = run({"--pattern", "in.mtx", "out.csrbin"});
  EXPECT_EQ(r.code, 2);
  EXPECT_NE(r.err.find("[FAIL] unknown option '--pattern'"), std::string::npos) << r.err;
  EXPECT_NE(r.err.find("Usage:"), std::string::npos) << r.err;
}

TEST_F(ConvertTest, HelpAndVersion) {
  const ProcessResult help = run({"--help"});
  EXPECT_EQ(help.code, 0);
  EXPECT_NE(help.out.find("Usage:"), std::string::npos);
  const ProcessResult version = run({"--version"});
  EXPECT_EQ(version.code, 0);
  EXPECT_FALSE(version.out.empty());
}

}  // namespace
