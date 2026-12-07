// The main function of each runner program (docs/architecture.md, 13.8). It
// is in the OBJECT library sagmal_runner_main, not in the static library
// sagmal_runner, so a unit test that links sagmal_runner keeps the main
// function of GoogleTest. SAGMAL_CASES_DIR is the folder of the small kernel
// cases (13.20).

#include "runner/run_main.hpp"

int main(int argc, char** argv) { return sagmal::run_main(argc, argv, SAGMAL_CASES_DIR); }
