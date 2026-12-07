// Tests of the verdict texts (docs/architecture.md, 13.5; ADR-004, point 3).

#include "sagmal/core/internal/verdict.hpp"

#include <gtest/gtest.h>

#include <optional>

namespace sagmal {
namespace {

TEST(Verdict, NamesOfAdr004) {
  EXPECT_EQ(status_name(Status::ok), "ok");
  EXPECT_EQ(status_name(Status::fail), "fail");
  EXPECT_EQ(status_name(Status::skip), "skip");
  EXPECT_EQ(failure_name(Failure::none), "");
  EXPECT_EQ(failure_name(Failure::wrong_result), "wrong_result");
  EXPECT_EQ(failure_name(Failure::exception), "exception");
  EXPECT_EQ(failure_name(Failure::crash), "crash");
  EXPECT_EQ(failure_name(Failure::timeout), "timeout");
}

TEST(Verdict, InversesAndUnknownTexts) {
  for (const Status status : {Status::ok, Status::fail, Status::skip}) {
    EXPECT_EQ(status_from_name(status_name(status)), status);
  }
  for (const Failure failure : {Failure::none, Failure::wrong_result, Failure::exception,
                                Failure::crash, Failure::timeout}) {
    EXPECT_EQ(failure_from_name(failure_name(failure)), failure);
  }
  EXPECT_EQ(status_from_name("OK"), std::nullopt);
  EXPECT_EQ(status_from_name(""), std::nullopt);
  EXPECT_EQ(failure_from_name("none"), std::nullopt);
  EXPECT_EQ(failure_from_name("crash "), std::nullopt);
}

TEST(Verdict, DefaultIsOk) {
  const Verdict verdict;
  EXPECT_EQ(verdict.status, Status::ok);
  EXPECT_EQ(verdict.failure, Failure::none);
  EXPECT_TRUE(verdict.message.empty());
}

}  // namespace
}  // namespace sagmal
