// Tests of the build data and the text of --version (docs/architecture.md,
// 13.12).

#include "sagmal/core/internal/build_info.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <string>
#include <string_view>

#include "sagmal/version.hpp"

namespace sagmal {
namespace {

bool is_commit(std::string_view commit) {
  if (commit == "unknown") {
    return true;
  }
  constexpr std::string_view dirty = "-dirty";
  if (commit.size() == 40 + dirty.size() && commit.substr(40) == dirty) {
    commit = commit.substr(0, 40);
  }
  if (commit.size() != 40) {
    return false;
  }
  return std::ranges::all_of(
      commit, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

TEST(BuildInfo, VersionTextExact) {
  const BuildInfo info{"0.1.0", "0f2ea6d1c0ffee00000000000000000000000000-dirty", "GNU 15.2.0",
                       "Debug", "5.2.2"};
  const std::array<std::string_view, 2> backends{"Serial", "OpenMP"};
  EXPECT_EQ(version_text(info, backends),
            "sagmal 0.1.0\n"
            "commit 0f2ea6d1c0ffee00000000000000000000000000-dirty\n"
            "compiler GNU 15.2.0\n"
            "build_type Debug\n"
            "kokkos 5.2.2\n"
            "backends Serial OpenMP\n"
            "schema 1\n");
}

TEST(BuildInfo, VersionTextWithoutBackends) {
  const BuildInfo info{"1.0.0", "unknown", "Clang 14.0.0", "Release", "5.2.2"};
  const std::string text = version_text(info, {});
  EXPECT_NE(text.find("\nbackends\nschema 1\n"), std::string::npos);
}

TEST(BuildInfo, GeneratedValues) {
  const BuildInfo& info = build_info();
  EXPECT_EQ(&info, &build_info());
  EXPECT_EQ(info.version, version_string);
  EXPECT_TRUE(is_commit(info.commit)) << info.commit;
  EXPECT_NE(info.compiler.find(' '), std::string::npos) << info.compiler;
  EXPECT_FALSE(info.build_type.empty());
  EXPECT_FALSE(info.kokkos_version.empty());
  EXPECT_EQ(csv_schema, 1);
}

}  // namespace
}  // namespace sagmal
