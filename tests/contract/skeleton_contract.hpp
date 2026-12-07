// The fixture of the contract tests of the skeletons: the program
// sagmal_skeleton_runner as a process, in a temporary folder.
// skeleton_contract_test.cpp tests the skeletons of the kernels;
// skeleton_contract_cc_test.cpp tests those of cc, which the public version
// can hold back (ADR-014).

#pragma once

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "support/process.hpp"
#include "support/temp_dir.hpp"

namespace sagmal::testing::contract {

class SkeletonContractTest : public ::testing::Test {
 protected:
  [[nodiscard]] ProcessResult run(const std::vector<std::string>& args) const {
    return run_program(SAGMAL_SKELETON_RUNNER, args, dir.path());
  }

  TempDir dir;
};

}  // namespace sagmal::testing::contract
