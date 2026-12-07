# Changelog

This file lists the changes of the framework that its users notice: the
students and the course staff. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before the
hand-out to the students, the versions are 0.x.

## [Unreleased]

## [0.2.0] – 2026-12-07

### Added

- The student guide: `README.md` (the framework, the runner, the small
  cases, the graph suite, the CSV output, bwJupyter and an own computer),
  `QUICKSTART.md` (the first session on bwJupyter, step by step) and
  `docs/development.md` (the build and the tests of the framework itself).
- The student template, the repository `sagmal-kit/sagmal-student-template`.
  Its `CMakeLists.txt` gets the framework at a release tag and makes the
  program `runner` from the files in `src/`. It has the presets
  `host-release`, `host-debug`, `host-sanitize` and `gpu-release`, the
  skeletons of K1 and K2, and a CI workflow. The CI looks for the headers
  of forbidden library functions, builds with the sanitizers and runs K1
  and K2 on the small cases in the course image.
- The student-facing header `sagmal/core/csr_view.hpp` has `CsrResult<V>`,
  the result of the kernel K2 without a mask: the size, `row_ptr`,
  `col_idx` and the values. `pattern_view` gives the view of a matrix
  without its values, on the host and in `sagmal/device/device.hpp` on the
  device. It copies no data.
- The text format `sagmal-matrix 1` for a sparse matrix. The first line
  gives the kind (`real`, `int` or `pattern`) and the size. Then one line
  `<row> <column> <value>` follows for each entry, with indices from 0. A
  `pattern` file has no value.
- The semiring `PlusPair` in `sagmal/kernels/semiring.hpp`: each product is
  1, so the result counts the products. It reads no matrix value.
- The check of K2. A result without a mask must have the size of the
  product, a valid `row_ptr`, columns inside the matrix and no column two
  times in a row (K2.1, K2.2). The check sorts its rows outside the
  measured time. K2.3 compares the result with the expected result: entry
  by entry for a small case, and by 64 block hashes on a graph. A masked
  result has one value for each entry of the mask. Each run must count
  exactly one kernel call on the timer line.
- Kernel K2 (SpGEMM with a mask), the part `spgemm`: the header
  `sagmal/kernels/spgemm.hpp` with the macro `SAGMAL_REGISTER_SPGEMM`. The
  form `seq` needs the functions `seq` (without a mask) and `seq_masked`.
  The form `kokkos` needs `kokkos_masked`. The framework instantiates them
  with the test semirings `plus-times`, `plus-pair` and `plus-second`.
- On a graph, the part `spgemm` runs four cases. `plus-times/a` and
  `plus-pair/a` calculate A ⊗ A with the mask A, in both forms.
  `plus-second/none` and `plus-pair/none` calculate R ⊗ A without a mask,
  in the form `seq` only. R has one row for each group of four vertices.
  For a graph file in a folder `large`, the form `seq` runs only the cases
  without a mask. With `--mode seq`, a `--case` that selects only masked
  cases of such a graph is a wrong use.
- The CSV rows of `spgemm` have the columns `p_semiring`, `p_mask`,
  `p_input`, `q_products` and `q_result_entries`. `q_products` is the
  number of products of the case. For a masked case on a graph, the value
  comes from the reference data. Without it, the worker counts the products
  on a symmetric graph with at most 10 million entries.
- Before each masked call, the framework fills the result with a sentinel
  value. Thus an entry that the kernel does not write fails the check. The
  full result of `--result-dir` shows such an entry as `.`.
- 63 small cases of K2 in `tests/data/cases/spgemm/`: nine inputs, each
  with and without masks. The inputs are Matrix Market files; the masks and
  the expected results use the format `sagmal-matrix 1`. A call of the part
  `spgemm` without `--graph` and `--generator` runs them. A failure names
  the case, the row and the column of the first wrong entry.
- The skeleton `skeletons/spgemm.hpp`, registered in
  `skeletons/kernels.cpp`. It compiles. The check rejects its result,
  except in the masked small cases whose mask has no entry.
- The reference data files of the small test graphs in
  `tests/data/graphs/` and `tests/data/ref/` also hold the records of K2:
  the input rule, the masked products and the fingerprints of the four
  cases. The records of K1 do not change.
- For the course staff: the tools that write the reference data and the
  expected results of the small cases also write the data of K2, and the
  SciPy check also checks it. The version for the students does not
  contain these tools.

### Changed

- The public version holds back the parts `fastsv` and `sv` (connected
  components) with their header, their skeletons and their tests. The parts
  of all graph algorithms come in a later version, for all students at the
  same time. The runner of the public version lists only `spmv` and
  `spgemm`.
- The graph suite has smaller Kronecker graphs: `kron_g500-logn16` in the
  group `medium` and `kron_g500-logn18` in the group `large`, in place of
  `kron_g500-logn18` and `kron_g500-logn20` (ADR-012, note of 2026-12-03).
  `tools/fetch_suite.cmake` downloads the new list.
- The runner makes one plan of cases for each form, because a case can run
  in one form only. A form without a selected case starts no worker and
  writes no row. The runner prints one `[INFO]` line for it. With `--mode
  seq` or `--mode kokkos`, a `--case` that selects no case of this form is a
  wrong use.

### Fixed

- A worker can end, send a broken message or reach the time limit after
  the rows of all its runs, but before its end message. The runner now
  prints a `[FAIL]` line for it and exits with the code 1. Before, it
  printed no `[FAIL]` line and exited with the code 0.

## [0.1.0] – 2026-12-02

### Added

- A CMake build with the presets `host-debug`, `host-release`,
  `host-sanitize` and `gpu-release`. `ctest --preset <name>` runs the tests.
- The build uses an installed Kokkos 5.2.2 or downloads it. It stops with a
  message when an installed Kokkos lacks a backend that the build requests.
- The header `sagmal/version.hpp` gives the version of the framework as
  three numbers. The first version is 0.1.0.
- The course image for bwJupyter (`docker/Dockerfile`): GCC 12, CUDA 12.2,
  CMake, Ninja, and Kokkos 5.2.2 with the backends Serial and OpenMP, and with
  Serial, OpenMP and Cuda.
- The build uses an installed Kokkos Kernels 5.2.2 or downloads it, with
  LAPACK and BLAS. The build needs LAPACK and BLAS on the machine, for
  example the package `liblapack-dev` of Ubuntu. Without them, the
  configuration stops with a message that names this package. The target
  `sagmal::kokkos` links Kokkos, Kokkos Kernels and LAPACK.
- The course image contains Kokkos Kernels 5.2.2 next to each Kokkos, and the
  LAPACK and BLAS of netlib. `cmake/install_kokkos.cmake` installs Kokkos
  Kernels into the folder of Kokkos.
- The core library `sagmal_core` (C++ standard library only): CSR matrices
  and graphs in normal form, a reader for Matrix Market files with one
  `[WARN]` line for each type of correction, the binary graph format
  `.csrbin` (reader and writer), ten small graph generators, seed weights,
  the reference data file `.ref` (reader and writer), the CSV writer
  (RFC 4180, append only with an equal header), the clock, and the timers
  `KernelTimer` and `PhaseTimer` with `RunContext`.
- The student-facing headers `sagmal/core/types.hpp`,
  `sagmal/core/csr_view.hpp`, `sagmal/core/timer.hpp` and
  `sagmal/core/run_context.hpp`.
- The option parser of the runner with `--help` and the defaults of all
  options. The runner program itself comes later.
- Test graphs and broken input files in `tests/data/`.
- The weights of a graph file are integers from 1 to 1024. A part that uses
  weights refuses a file with another weight, with an error that names the
  file, the line or byte, and the value. The weights from the seed have the
  same range.
- The runner program. The CMake function `sagmal_add_runner(<name> SOURCES
  <file>...)` builds it from the files of a student. One call runs one part
  with its variants in the forms `seq` and `kokkos`. Each variant and form
  runs in its own worker process. Thus a variant that crashes, aborts or
  hangs gets `fail` rows with `crash` or `timeout`, and the other variants
  still run.
- The runner writes one CSV row for each run: the build data, the part,
  the variant, the form, the backend, the threads, the CPU, the graph, the
  seed, the verdict, the times and the columns of the part. Without
  `--csv`, the rows go to `stdout`. A print of student code goes to
  `stderr`. The summary on `stderr` counts the runs. The exit code is 0, 1
  (a failed run or an error line), 2 (a wrong use) or 3 (an environment
  failure, for example a missing backend).
- New options of the runner: `--list` shows the registered variants;
  `--result-dir <folder>` writes the full result of each variant, form and
  case into a text file; `--case <key>` also selects a group of cases.
  `--version` shows the version, the commit, the compiler, the build type,
  the Kokkos version and the backends.
- The runner checks the options for the part: a kernel without `--graph`
  and `--generator` runs its small cases, and the other parts stop with
  "give --graph or --generator". `--param` is a wrong use for the parts
  `spmv`, `fastsv` and `sv`.
- Kernel K1 (SpMV): the header `sagmal/kernels/spmv.hpp` with the macro
  `SAGMAL_REGISTER_SPMV`, the five test semirings in
  `sagmal/kernels/semiring.hpp`, and the check of K1. On a graph, the check
  runs 10 cases (five semirings, with and without a mask). It checks the
  timer line, the rows outside the mask and the result.
- 95 small cases of K1 in `tests/data/cases/spmv/`, with their inputs and
  expected results as text files. A call of the part `spmv` without
  `--graph` and `--generator` runs them. A failure names the case and the
  first wrong row.
- Connected components, the parts `fastsv` (G1) and `sv` (G2): the header
  `sagmal/problems/cc.hpp` with the macro `SAGMAL_REGISTER_CC`, and the
  check of the labels (CC.1 to CC.3, at least one kernel call, the counter
  `rounds`).
- The student-facing headers `sagmal/device/device.hpp` (the matrix in the
  memory of the backend, and the timers `DeviceKernelTimer` and
  `DevicePhaseTimer`) and `sagmal/registry/forms.hpp` (the forms of a
  variant).
- The skeletons in `skeletons/`: `spmv.hpp` with `kernels.cpp`, and
  `fastsv.cpp` and `sv.cpp`. Each one compiles and registers itself, and
  the check rejects its result.
- A variant that states a form and lacks its function stops the build with
  one message that shows the expected signature.
- Reference data files (`.ref`) for the small test graphs in
  `tests/data/graphs/` and for generated test graphs in `tests/data/ref/`.
- For the course staff: tools that write the reference data and the
  expected results of the small cases, and check them with SciPy. The
  version for the students does not contain these tools.
- The Kokkos forms run on an NVIDIA GPU with `--backend Cuda` in a build
  with the preset `gpu-release`. The column `device` gives the name of the
  GPU. Without a GPU, such a build stops each Kokkos form with "no GPU
  found" and the exit code 3, also for `Serial` and `OpenMP`.
- The converter `sagmal_convert` (`tools/`): it reads a Matrix Market file,
  makes the graph undirected, keeps its pattern (or, with `--values`, its
  weights) and its largest connected component, and writes a `.csrbin`
  file.
- The script `tools/fetch_suite.cmake` makes the folder of the graph suite:
  it downloads the ten graphs, checks their SHA-256 hashes, converts them,
  and writes the file `SHA256SUMS`.
- The course image contains the licence texts of its packages in
  `/opt/sagmal/licenses`. A version tag uploads the image to the GitHub
  Container Registry.

### Changed

- The option parser accepts a call without `--graph` and `--generator`.
  Without a graph, `--reference` and `--seed` are a wrong use.
- The Matrix Market reader and the reader of the reference data show a
  byte outside ASCII in a message as `?`.
- The example reference data file with invented values is now
  `tests/data/reference/example.ref`. `tests/data/graphs/triangle.ref` now
  holds the real reference data of `triangle.mtx` for seed 1.
- Without `--threads` and without `OMP_NUM_THREADS`, a Kokkos form starts
  as many CPU threads as the CPU share of the container allows (the cgroup
  file `cpu.max`), for example 8 on bwJupyter. The warning for too many
  threads uses the same number.
