// The folder tests/data. Only a test program with the option TEST_DATA of
// sagmal_add_test() can use it.

#pragma once

#include <filesystem>

#ifndef SAGMAL_TEST_DATA_DIR
#error "SAGMAL_TEST_DATA_DIR is not defined: give the test program the option TEST_DATA"
#endif

namespace sagmal::testing {

inline std::filesystem::path test_data_dir() { return {SAGMAL_TEST_DATA_DIR}; }

}  // namespace sagmal::testing
