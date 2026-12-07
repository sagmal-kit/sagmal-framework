# Development of the framework

This file is for the people who change the framework itself. As a student,
you do not need it. Read [README.md](../README.md) and
[QUICKSTART.md](../QUICKSTART.md) instead.

## 1. Requirements

The requirements of README section 11.1 apply, with these additions:

- GoogleTest 1.17.0 for the tests. The build downloads it, so the first
  configure needs network access (section 2.3).
- Clang 14 works with the C++ library of GCC 12. It cannot compile
  Kokkos 5.2.2 with the C++ library of GCC 14.
- For the preset `gpu-release`: CUDA 12.2 or newer, an NVIDIA GPU, and an
  installed Kokkos with the backend `Cuda` (section 3.1).

The course image contains all of these (section 6).

## 2. Build and test

### 2.1 Presets

Run the commands in the root folder of the framework:

```sh
cmake --preset host-debug
cmake --build --preset host-debug -j 4
ctest --preset host-debug
```

| Preset | Build |
|--------|-------|
| `host-debug` | Debug build, Kokkos backends `Serial` and `OpenMP` |
| `host-release` | Optimized build, Kokkos backends `Serial` and `OpenMP` |
| `host-sanitize` | Debug build with the sanitizers `address` and `undefined` |
| `gpu-release` | Optimized build, Kokkos backends `Serial`, `OpenMP` and `Cuda` |

Each preset builds in `build/<preset>`. As the top project, the framework
sets the build type `Release` if you give no build type.

`ctest --preset <name>` runs all tests without the label `slow`. Each test
has one of the layer labels `unit`, `integration` and `contract`. For
example, `ctest --preset host-debug -L unit` runs only the unit tests. CTest
runs each test of Kokkos code with one thread and with more than one
thread.

### 2.2 Test programs

With the tests, the build also makes four runner programs. Two of them are
important:

- `build/<preset>/tests/contract/sagmal_skeleton_runner` runs the skeletons
  in `skeletons/`. The skeletons calculate nothing, so most runs fail. The
  contract tests use this program.
- `sagmal_test_runner` runs the test variants of the end-to-end tests in
  `tests/integration/runner/`.

The programs `runner_fake_program` and `runner_duplicate_program` test the
process handling and the errors of the registration.

### 2.3 GoogleTest without network access

The build downloads GoogleTest 1.17.0 and checks its SHA-256 hash. Without
network access, download the sources on another computer:

```sh
cmake -DDEST=deps -DPACKAGES=googletest -P cmake/fetch_sources.cmake
```

Copy the folder `deps/googletest` to the computer without network access.
Then configure with its path:

```sh
cmake --preset host-debug \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=$PWD/deps/googletest
```

### 2.4 Format

The code follows `.clang-format`. CI checks it with clang-format 18.1.8:

```sh
git ls-files -z -- '*.cpp' '*.hpp' '*.hpp.in' \
  | xargs -0 clang-format --dry-run --Werror
```

## 3. Kokkos and Kokkos Kernels

### 3.1 Kokkos

The build uses an installed Kokkos 5.2.2 if CMake finds one. CMake looks
first in `Kokkos_ROOT`, a CMake variable or an environment variable. With
CMake 3.27 or newer, it also looks in `KOKKOS_ROOT`. If no such root is set,
CMake looks in the environment variable `SAGMAL_KOKKOS_HOST_ROOT`. For a
build with the backend `Cuda`, it looks in `SAGMAL_KOKKOS_CUDA_ROOT`. The
course image sets these two variables. If CMake finds no Kokkos 5.2.2, the
build downloads it and builds it one time in the build folder.

An installed Kokkos has fixed backends. If it lacks a backend that the build
requests, the configuration stops with a message that names the backend.

A build folder keeps the Kokkos that CMake found. If the root changes, CMake
looks for Kokkos again. This also occurs when a change of
`SAGMAL_ENABLE_CUDA` selects the other of the two environment variables.

A `Kokkos_DIR` that you set yourself has priority over all roots. It stays
when a root changes. Remove it with `-UKokkos_DIR`.

The preset `gpu-release` needs an installed Kokkos with the backend `Cuda`
in `SAGMAL_KOKKOS_CUDA_ROOT`, as in the course image.

### 3.2 Kokkos Kernels

The build also needs Kokkos Kernels 5.2.2 with LAPACK and BLAS. An installed
Kokkos Kernels works only with the Kokkos that built it. Thus CMake looks for
it only in the folder of the installed Kokkos. The script
`cmake/install_kokkos.cmake` and the course image put the two libraries into
one folder. To use a Kokkos Kernels in another folder, set
`KokkosKernels_ROOT` or `KokkosKernels_DIR`. If CMake finds no Kokkos
Kernels 5.2.2, the build downloads Kokkos Kernels and builds it one time in
the build folder. The build also does this when it downloads Kokkos.

The build makes no explicit template instantiations of Kokkos Kernels. A
program that uses a template of Kokkos Kernels compiles it itself.

LAPACK and BLAS must have the function names of gfortran: lower case with one
underscore at the end. On Ubuntu, install `liblapack-dev`. If CMake finds no
such LAPACK, the configuration stops with a message that names this package.

## 4. Options

| Option | Default | Effect |
|--------|---------|--------|
| `SAGMAL_ENABLE_OPENMP` | `ON` | Kokkos backend `OpenMP` for the CPU threads. |
| `SAGMAL_ENABLE_CUDA` | `OFF` | Kokkos backend `Cuda` for an NVIDIA GPU. |
| `SAGMAL_CUDA_ARCH` | `ADA89` | The GPU architecture of a downloaded Kokkos (NVIDIA L40S). |
| `SAGMAL_WARNINGS_AS_ERRORS` | `OFF` | Each compiler warning is an error. CI sets it. |
| `SAGMAL_SANITIZERS` | empty | The sanitizers: a list of `address` and `undefined`. |
| `SAGMAL_COVERAGE` | `OFF` | Line coverage with gcov. |
| `SAGMAL_CLANG_TIDY` | `OFF` | clang-tidy 18 during the build. |
| `SAGMAL_BUILD_TESTS` | `ON` for the top project | Build the tests of the framework. |
| `SAGMAL_BUILD_TOOLS` | `ON` for the top project | Build the tools of the graph suite (`sagmal_convert`). |

The options `SAGMAL_WARNINGS_AS_ERRORS`, `SAGMAL_SANITIZERS`,
`SAGMAL_COVERAGE` and `SAGMAL_CLANG_TIDY` apply to the framework code. They
also apply to the files of each runner that `sagmal_add_runner` makes. They
do not apply to Kokkos and GoogleTest.

Give a list of sanitizers in quotes, because the shell ends a command at a
`;`:

```sh
cmake --preset host-debug -DSAGMAL_SANITIZERS="address;undefined"
```

When the framework is a dependency of a student repository, the options
`SAGMAL_BUILD_TESTS` and `SAGMAL_BUILD_TOOLS` are `OFF`. Thus a student
build does not download GoogleTest.

## 5. Scripts

These CMake scripts run without a project (`cmake -D... -P <script>`). The
head of each script describes its arguments.

- `cmake/install_kokkos.cmake` installs Kokkos 5.2.2 with the selected
  backends, and Kokkos Kernels 5.2.2 into the same folder. The course image
  and the cache of CI use it.
- `cmake/fetch_sources.cmake` downloads the sources of GoogleTest or Kokkos
  with up to three attempts. It checks the SHA-256 hash of each archive. CI
  gives the sources to CMake with `FETCHCONTENT_SOURCE_DIR_<NAME>`.
- `tools/fetch_suite.cmake` makes the folder of the graph suite: it
  downloads the ten graphs, checks their hashes and converts them with
  `sagmal_convert`. README section 11.3 shows its use.

## 6. The course image

`docker/Dockerfile` defines the course image for bwJupyter. It contains
Jupyter, GCC 12, CUDA 12.2, CMake, Ninja, LAPACK and BLAS. It also contains
Kokkos 5.2.2 with Kokkos Kernels 5.2.2 two times: with and without the
backend `Cuda`. The licence texts of its packages, among them the CUDA
EULA, are in `/opt/sagmal/licenses`. The course team publishes the image as
`ghcr.io/mkirilin/sagmal-course:<version>`.

Build it from the root folder of the framework:

```sh
docker build --file docker/Dockerfile --tag sagmal-course .
```

## 7. Known limits

### 7.1 The address sanitizer of GCC 12

The address sanitizer of GCC 12 can stop a program at random with
`AddressSanitizer:DEADLYSIGNAL`. This occurs on a Linux kernel that
randomizes the mmap addresses with more than 28 bits, for example with
`vm.mmap_rnd_bits=32`. Then the preset `host-sanitize` fails in the course
image. There are three solutions:

- On such a host, set `vm.mmap_rnd_bits=28`.
- Run the program with `setarch "$(uname -m)" -R`, which turns the address
  randomization off. In a container, this needs the option
  `--security-opt seccomp=unconfined`.
- Use a newer compiler outside the image. We checked GCC 15, Clang 18 and
  Clang 22.

### 7.2 Clang 14

Clang 14 is the oldest supported Clang. It works with the C++ library of
GCC 12. It cannot compile Kokkos 5.2.2 with the C++ library of GCC 14.
