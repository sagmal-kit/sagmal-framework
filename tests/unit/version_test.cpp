// Unit tests of the version header (rules/layer-2/library.md: semantic
// versioning with three numbers).

#include "sagmal/version.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {

TEST(Version, TextIsTheThreeNumbersWithDots) {
  const std::string expected = std::to_string(sagmal::version_major) + "." +
                               std::to_string(sagmal::version_minor) + "." +
                               std::to_string(sagmal::version_patch);
  EXPECT_EQ(sagmal::version_string, expected);
}

TEST(Version, MacrosAgreeWithTheConstants) {
  EXPECT_EQ(SAGMAL_VERSION_MAJOR, sagmal::version_major);
  EXPECT_EQ(SAGMAL_VERSION_MINOR, sagmal::version_minor);
  EXPECT_EQ(SAGMAL_VERSION_PATCH, sagmal::version_patch);
}

TEST(Version, NumbersAreNotNegative) {
  EXPECT_GE(sagmal::version_major, 0);
  EXPECT_GE(sagmal::version_minor, 0);
  EXPECT_GE(sagmal::version_patch, 0);
}

}  // namespace
