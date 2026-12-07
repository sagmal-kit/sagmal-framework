// Tests of the name rules.

#include "sagmal/core/internal/names.hpp"

#include <gtest/gtest.h>

#include <initializer_list>
#include <string>
#include <string_view>

namespace sagmal {
namespace {

using Rule = bool (*)(std::string_view) noexcept;

void expect_accepts(Rule rule, std::initializer_list<std::string> names) {
  for (const auto& name : names) {
    EXPECT_TRUE(rule(name)) << "'" << name << "'";
  }
}

void expect_refuses(Rule rule, std::initializer_list<std::string> names) {
  for (const auto& name : names) {
    EXPECT_FALSE(rule(name)) << "'" << name << "'";
  }
}

TEST(Names, Part) {
  expect_accepts(names::is_part, {"spmv", "0", "cc-fastsv", "a" + std::string(31, '-')});
  expect_refuses(names::is_part,
                 {"", "-a", "SpMV", "a_b", "a b", "a#", "a" + std::string(32, 'b')});
}

TEST(Names, Variant) {
  expect_accepts(names::is_variant, {"seq", "kokkos_hash", "9-a_b", "a" + std::string(63, '_')});
  expect_refuses(names::is_variant,
                 {"", "_a", "-a", "Seq", "a.b", "a b", "a#", "a" + std::string(64, 'b')});
}

TEST(Names, Key) {
  expect_accepts(names::is_key,
                 {"a", "plus-times/none", "K1:mask=0.5", "A+B_c", std::string(128, 'x')});
  expect_refuses(names::is_key, {"", "a b", "a#", "a,b", "a\tb", std::string(129, 'x')});
}

TEST(Names, Column) {
  expect_accepts(names::is_column, {"a", "time_s", "c_kernel_calls", "a" + std::string(63, '1')});
  expect_refuses(names::is_column,
                 {"", "1a", "_a", "Time", "a-b", "a b", "a#", "a" + std::string(64, 'b')});
}

TEST(Names, Measure) {
  expect_accepts(names::is_measure, {"a", "rounds", "t_2", "a" + std::string(31, '_')});
  expect_refuses(names::is_measure,
                 {"", "1a", "_a", "Rounds", "a-b", "a b", "a#", "a" + std::string(32, 'b')});
}

TEST(Names, Generator) {
  expect_accepts(names::is_generator, {"gnm", "gnm-directed", "r2", "a" + std::string(31, '-')});
  expect_refuses(names::is_generator,
                 {"", "1a", "-a", "Gnm", "a_b", "a b", "a#", "a" + std::string(32, 'b')});
}

}  // namespace
}  // namespace sagmal
