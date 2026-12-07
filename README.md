# SAGMAL framework

This framework runs and checks the programming project of the course SAGMAL
(Scalable Graph and Sparse Matrix Algorithms for Learning, KIT, winter term
2026/27). You write the kernels. The framework does the rest: it builds your
code, reads the graphs and makes the inputs. It then calls your functions,
checks each result and measures the time. At the end it writes one CSV row
for each run.

This README is the student guide of the framework. The task sheets on ILIAS
tell you what to do. This README tells you how to do it with the framework.

## Contents

1. [What this version contains](#1-what-this-version-contains)
2. [Where you work](#2-where-you-work)
3. [Your repository and the build](#3-your-repository-and-the-build)
4. [What you write](#4-what-you-write)
5. [Rules for your code](#5-rules-for-your-code)
6. [The runner](#6-the-runner)
7. [The small cases](#7-the-small-cases)
8. [The graph suite](#8-the-graph-suite)
9. [The CSV output](#9-the-csv-output)
10. [bwJupyter](#10-bwjupyter)
11. [Your own computer](#11-your-own-computer)
12. [Licence and notes](#12-licence-and-notes)

## 1. What this version contains

This is version `v0.2.0`, the first public version. It contains two parts:

| Part | Kernel | Forms |
|------|--------|-------|
| `spmv` | K1: sparse matrix times dense vector, with an optional mask | sequential, Kokkos |
| `spgemm` | K2: sparse matrix times sparse matrix, with a mask | sequential, Kokkos |

The parts of the graph algorithms come in a later version, for all students
at the same time. With that version, you get a new skeleton file and the
part of your graph algorithm. That version also describes the counters and
the interfaces of the graph algorithms.

The Kokkos form is one source for the CPU threads and for the GPU. The
framework compiles it for each Kokkos backend of the build: `Serial`,
`OpenMP` and, in a GPU build, `Cuda`.

## 2. Where you work

You can work in two places:

- **bwJupyter** (recommended). The course profile has all tools, the graph
  suite and an NVIDIA L40S GPU. The link to the profile is on ILIAS. Read
  [QUICKSTART.md](QUICKSTART.md) for your first session. Section 10 lists
  the limits of bwJupyter.
- **Your own computer** with Linux or WSL2. You can make the sequential form
  and the CPU form of Kokkos there. For the GPU form, use bwJupyter.
  Section 11 lists the requirements.

## 3. Your repository and the build

### 3.1 The files of your repository

You get a private repository `sagmal-kit/sagmal-ws2627-sNN` on GitHub.
`sNN` is your student tag, for example `s07`. The repository comes from the
student template and contains these files:

| File | Content |
|------|---------|
| `src/spmv.hpp` | Your kernel K1 (struct `MySpmv`). |
| `src/spgemm.hpp` | Your kernel K2 (struct `MySpgemm`). |
| `src/kernels.cpp` | The registration of the two kernels. |
| `CMakeLists.txt` | The build. It gets the framework and makes the program `runner`. |
| `CMakePresets.json` | The four presets of the build (section 3.3). |
| `.github/workflows/ci.yml` | The CI of your repository (section 5.4). |
| `.gitignore` | Keeps `build/`, the result folders `results*/` and the CSV files in the root folder out of git. |
| `README.md` | A short note on the repository, with the first commands and the links to this README and `QUICKSTART.md`. |

The skeletons in `src/` compile, but they calculate nothing. Thus most
checks fail until you write the kernels.

### 3.2 How the build gets the framework

Your `CMakeLists.txt` gets the public framework from GitHub at a fixed
version:

```cmake
include(FetchContent)
FetchContent_Declare(sagmal
  GIT_REPOSITORY https://github.com/sagmal-kit/sagmal-framework.git
  GIT_TAG v0.2.0
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(sagmal)

sagmal_add_runner(runner SOURCES src/kernels.cpp)
```

The function `sagmal_add_runner` makes the program `runner` from your files
and the framework. It compiles your files directly into the program. It also
links Kokkos, Kokkos Kernels, LAPACK and BLAS.

The same `CMakeLists.txt` sets the build type `Release` if you give no
build type. It also sets C++20 without compiler extensions.

When the course team releases a new framework version, change only the tag
`GIT_TAG`. Then configure and build again. Do not change the other lines of
the block.

### 3.3 Presets and build folders

Run each command in the root folder of your repository.

| Preset | Build | Use it for |
|--------|-------|------------|
| `host-release` | Optimized, backends `Serial` and `OpenMP` | The CPU forms and the time measurements on the CPU. |
| `host-debug` | Debug, backends `Serial` and `OpenMP` | A debugger. |
| `host-sanitize` | Debug, with the sanitizers `address` and `undefined` | Memory errors and undefined behaviour. CI uses it. |
| `gpu-release` | Optimized, backends `Serial`, `OpenMP` and `Cuda` | The GPU form on bwJupyter. Its program needs a GPU. |

Configure and build with a preset:

```sh
cmake --preset gpu-release
cmake --build --preset gpu-release -j 4
```

- The program is `build/<preset>/runner`, for example
  `build/gpu-release/runner`.
- The first configure downloads the framework. Its sources are in
  `build/<preset>/_deps/sagmal-src`. You find the framework headers and
  the small cases there.
- Give `-j 4` to each build. Without `-j`, the build can start too many
  compiler jobs for the memory of a bwJupyter container.
- After a change of your code, run only the build command again.
- Do not move or rename the build folder or the repository after the
  configure step. The runner reads the small cases from a fixed path in the
  build folder. After a move, it stops with `the small cases are not in the
  place of the build; build the runner again`. Then delete the build folder,
  and configure and build again.

The framework compiles your files with its warning flags. The sanitizers of
`host-sanitize` also apply to your files.

## 4. What you write

### 4.1 Types and matrices

From the framework, include only the header of your kernel:
`sagmal/kernels/spmv.hpp` or `sagmal/kernels/spgemm.hpp`. It gives you all
types below, and Kokkos.

| Type | Meaning |
|------|---------|
| `sagmal::index_t` | `std::int32_t`: vertex numbers, row and column indices. |
| `sagmal::offset_t` | `std::int64_t`: row offsets and numbers of entries. |
| `sagmal::weight_t` | `double`: weights and real results. |
| `sagmal::mask_t` | `std::uint8_t`: one flag of a K1 mask. |
| `sagmal::pattern_t` | The value type of a matrix without values. |

A sequential form gets a matrix as `sagmal::CsrView<V>`. A Kokkos form gets
it as `sagmal::DeviceCsr<V, Space>`. The two types have the same members:

- `rows` and `cols`, the size of the matrix;
- `row_ptr` with `rows + 1` offsets, and `col_idx`;
- `values`, but not in a matrix without values;
- `entries()`, the number of entries;
- `value(k)`, the value of entry `k`.

`CsrView` holds `std::span` members. `DeviceCsr` holds `Kokkos::View`
members in the memory of `Space`. In a Kokkos form, `Space` is
`Kokkos::Serial`, `Kokkos::OpenMP` or `Kokkos::Cuda`.

A matrix without values has the value type `pattern_t`. Its view has no
member `values`, and `value(k)` returns an empty `pattern_t`. Thus read each
matrix value with `value(k)`, never with `values[k]`. Then one kernel source
works for matrices with values and without values. The function
`sagmal::pattern_view(m)` gives the view of `m` without its values. It
copies no data. It exists for `CsrView` and for `DeviceCsr`.

The framework guarantees these properties of each input:

- The column indices of each row are in ascending order, with no index two
  times.
- The framework allocates each output of a known size before the call. The
  time of the allocation is not in your time.
- One host thread calls your function.
- In a Kokkos form, all inputs and outputs are in the memory of `Space`.

### 4.2 Forms and registration

Your kernel is a struct with two constants and one static function template
for each form:

```cpp
struct MySpmv {
  static constexpr std::string_view variant = "main";
  static constexpr sagmal::Forms forms = sagmal::seq_and_kokkos;
  // the functions of the forms
};
```

- `variant` is the name of the variant in the runner and in the CSV rows.
- `forms` is `sagmal::seq_only`, `sagmal::kokkos_only` or
  `sagmal::seq_and_kokkos`. A form that the variant does not state gets
  `skip` rows. Thus you can start with `seq_only`.

`src/kernels.cpp` registers each kernel one time:

```cpp
SAGMAL_REGISTER_SPMV(MySpmv);
SAGMAL_REGISTER_SPGEMM(MySpgemm);
```

The registration compiles each stated form with each test semiring
(section 4.3) and each backend of the build. If a function of a stated form
is missing, the build stops with one message. The message shows the
signature of the function. If a function does not compile for one test
semiring or one backend, the build also stops.

You can register more variants, for example a second K1 with another work
mapping (another way to share the rows among the threads). Give each variant its own struct and its own name. Two variants of
one part with the same name stop the runner at its start.

### 4.3 Semirings

The header `sagmal/kernels/semiring.hpp` defines the concept
`sagmal::Semiring`. A semiring is a struct with three types and three
static functions:

| Member | Meaning |
|--------|---------|
| `a_type` | The value type of the matrix `A`. |
| `x_type` | The value type of the vector `x` (K1) or of the matrix `B` (K2). |
| `value_type` | The value type of the result. |
| `zero()` | The neutral element of `add`: `add(zero(), v)` is `v`. It returns `value_type`. |
| `add(v, w)` | Adds two results. It returns `value_type`. |
| `mul(a, x)` | Multiplies one matrix value with one value of `x` or `B`. It returns `value_type`. |

The three types must be trivially copyable (a plain copy of the bytes copies
the value). The header also defines `sagmal::Pair<A, B>`, a pair with a
lexicographic order (first by the first member, then by the second).

The framework supplies six semirings. Some of them do not read the matrix
values: their `a_type` (or `x_type`) is `pattern_t`.

| Semiring | `add`, `mul` | `a_type` | `x_type` | `value_type` |
|----------|--------------|----------|----------|--------------|
| `PlusTimes<T>` | `+`, `*` | `T` | `T` | `T` |
| `PlusSecond<T>` | `+`, the value of `x` | `pattern_t` | `T` | `T` |
| `PlusPair<T>` | `+`, 1 | `pattern_t` | `pattern_t` | `T` |
| `MinSecond<T, Largest>` | `min`, the value of `x` | `pattern_t` | `T` | `T` |
| `MaxSecond<T>` | `max`, the value of `x` | `pattern_t` | `T` | `T` |
| `MaxWeightIndex` | `max`, the pair (matrix value, value of `x`) | `double` | `index_t` | `Pair<double, index_t>` |

You can write your own semiring in the same form. Mark each function
`KOKKOS_FUNCTION`, so that the Kokkos form can call it on the GPU.

The framework tests each kernel with these semirings. The CSV column
`p_semiring` names the test semiring of a row.

| Kernel | `p_semiring` (type) |
|--------|---------------------|
| K1 (`spmv`) | `plus-times` (`PlusTimes<double>`), `plus-second` (`PlusSecond<double>`), `min-second` (`MinSecond<index_t, INT32_MAX>`), `max-second-pair` (`MaxSecond<Pair<std::int64_t, index_t>>`), `max-weight-index` (`MaxWeightIndex`) |
| K2 (`spgemm`) | `plus-times` (`PlusTimes<double>`), `plus-pair` (`PlusPair<std::int64_t>`), `plus-second` (`PlusSecond<double>`) |

### 4.4 Kernel K1 (`spmv`)

K1 calculates `y = A ⊗ x` over a semiring `S`, with an optional mask. The
two functions are in `src/spmv.hpp`:

```cpp
template <sagmal::Semiring S>
static void seq(sagmal::CsrView<typename S::a_type> A,
                std::span<const typename S::x_type> x,
                std::span<typename S::value_type> y,
                std::span<const sagmal::mask_t> mask);

template <sagmal::Semiring S, class Space>
static void kokkos(const Space& exec,
                   sagmal::DeviceCsr<typename S::a_type, Space> A,
                   Kokkos::View<const typename S::x_type*, Space> x,
                   Kokkos::View<typename S::value_type*, Space> y,
                   Kokkos::View<const sagmal::mask_t*, Space> mask);
```

The contract:

- For each row `i`, `y(i)` is the `add` over the entries `k` of row `i` of
  `mul(A.value(k), x(A.col_idx[k]))`.
- A row without an entry gets `S::zero()`.
- An empty mask means "no mask". Then calculate each row.
- With a mask, calculate `y(i)` only where `mask(i)` is not zero. Each value
  other than 0 counts, not only 1. Do not write the other entries of `y`.
  They must keep their values.
- `x` and `y` do not overlap.
- In the Kokkos form, give `exec` to each parallel loop, for example
  `Kokkos::RangePolicy<Space>(exec, 0, A.rows)`.

### 4.5 Kernel K2 (`spgemm`)

K2 calculates `C = A ⊗ B` over a semiring `S`. It has three functions in
`src/spgemm.hpp`. The form `seq` needs `seq` and `seq_masked`. The form
`kokkos` needs `kokkos_masked`.

```cpp
template <sagmal::Semiring S>
static sagmal::CsrResult<typename S::value_type> seq(
    sagmal::CsrView<typename S::a_type> A,
    sagmal::CsrView<typename S::x_type> B);

template <sagmal::Semiring S>
static void seq_masked(sagmal::CsrView<typename S::a_type> A,
                       sagmal::CsrView<typename S::x_type> B,
                       sagmal::CsrView<sagmal::pattern_t> M,
                       std::span<typename S::value_type> c_values);

template <sagmal::Semiring S, class Space>
static void kokkos_masked(const Space& exec,
                          sagmal::DeviceCsr<typename S::a_type, Space> A,
                          sagmal::DeviceCsr<typename S::x_type, Space> B,
                          sagmal::DeviceCsr<sagmal::pattern_t, Space> M,
                          Kokkos::View<typename S::value_type*, Space> c_values);
```

The contract:

- `C(i, j)` is the `add` over the inner indices `l` with an entry `A(i, l)`
  and an entry `B(l, j)` of `mul(A(i, l), B(l, j))`.
- **Without a mask** (`seq`), build `C` and return it as a
  `sagmal::CsrResult`: `{rows, cols, row_ptr, col_idx, values}`. `rows` is
  the number of rows of `A`, and `cols` the number of columns of `B`.
  `row_ptr` has `rows + 1` offsets from 0. An entry of `C` exists only where
  one product or more goes. The columns of a row can be in any order, but no
  column can come two times. A default `CsrResult{}` fails the check.
- **With the mask `M`** (`seq_masked`, `kokkos_masked`), the result has the
  pattern of `M`. `c_values(k)` is the value of `C` at the position of
  entry `k` of `M`. It is `S::zero()` if no product goes there. The
  framework allocates `c_values`.
- The inputs `A`, `B` and `M` can share their arrays. Never write an input.
- The Kokkos form is the dot-product form. For each entry `(i, j)` of `M`,
  it intersects row `i` of `A` with column `j` of `B`.

**The column order of `B`.** The Kokkos form needs the columns of `B`. Make
them yourself, inside the kernel, so that their time is in your time. You
can use the transpose of Kokkos Kernels (header `KokkosSparse_Utils.hpp`):

- `KokkosSparse::Impl::transpose_matrix` for a matrix with values;
- `KokkosSparse::Impl::transpose_graph` for a matrix without values, for
  example `B` with `PlusPair`.

Know these facts of Kokkos Kernels 5.2.2:

- The transpose gives the entries of a row in no fixed order. Sort the rows
  after it, for example with `KokkosSparse::sort_crs_matrix` or
  `KokkosSparse::sort_crs_graph` (header `KokkosSparse_SortCrs.hpp`).
- The transpose takes no execution space instance. It runs on the default
  instance and waits for it.
- On the CPU, the two sort functions accept only some sort options. For the
  other options they throw an exception. Thus a sort option other than
  `DEFAULT` needs a choice for each backend.
- On the GPU, the sort option `DEFAULT` (a bulk sort) needs about 48 bytes
  of extra GPU memory for each entry. See section 10 for the GPU memory.

`KokkosSparse::Impl` is an internal namespace of Kokkos Kernels. The task
sheet lists the permitted and the forbidden library functions.

### 4.6 The timer line

The first line of each kernel function is the timer line. The skeletons
already have it. Do not remove it.

- In `seq` and `seq_masked`, write `const sagmal::KernelTimer timer;`.
- In `kokkos` and `kokkos_masked`, write
  `const sagmal::DeviceKernelTimer<Space> timer(exec);`. This timer calls
  `exec.fence()` (wait until all work of `exec` ends) before and after the
  kernel.

The timer counts the kernel calls. The check of each K1 and K2 run demands
exactly one counted call. A kernel without the timer line gets `fail` with
the message `timer line: 0 kernel calls; the first line of each kernel
function must be the timer line`. The column `time_s` of a K1 or K2 row
comes from the clock of the framework (section 9).

## 5. Rules for your code

### 5.1 General rules

- Do not change an input.
- Report an error with an exception. The run then gets `fail` with the
  failure `exception`.
- Take all random numbers from the seed of the run. Use no
  `std::random_device` and no clock as a source of random numbers. The
  kernels K1 and K2 need no random numbers.
- Keep the timer line (section 4.6).

### 5.2 Output

The runner keeps the standard output for the CSV rows. A print of your code
goes to the standard error, so it cannot reach the CSV rows. A print of a
global object before `main` can still reach the standard output. In that
case, use `--csv <file>`.

### 5.3 Library functions

You can use Kokkos and Kokkos Kernels 5.2.2. Do not use a library function
that does the work of K1, K2 or of your graph algorithm, for example
`KokkosSparse::spmv` or `KokkosSparse::spgemm`. The task sheet lists the
permitted and the forbidden functions.

### 5.4 The CI of your repository

The workflow `.github/workflows/ci.yml` runs after each push to `main`. It
runs in the course image and has three checks:

1. It looks in `src/` for an `#include` of a header of a forbidden library
   function. For example, `KokkosSparse.hpp` includes the headers of `spmv`
   and `spgemm`, so it is forbidden. Include only the headers that you
   need, for example `KokkosSparse_CrsMatrix.hpp`.
2. It builds your code with the preset `host-sanitize`.
3. It runs K1 and K2 on all small cases, in the forms `seq` and `kokkos`.

The job fails while a check of K1 or K2 fails. This is correct: the job
passes when your kernels are done. CI has no GPU, so it builds no GPU form.

A green job does not show that both forms exist. A form that your variant
does not state gets `skip` rows, and `skip` rows do not fail the job. Look
for the lines `[WARN] ... skip` in the log of the job.

## 6. The runner

### 6.1 One call

One call of the runner runs one part:

```sh
build/host-release/runner --part spmv --mode seq --repetitions 1
```

The runner runs each selected variant in each selected form. It runs each
case `--repetitions` times. Each variant and form runs in its own worker
process. Thus a crash or a hang of one variant gives `fail` rows, and the
other variants still run.

The CSV rows go to the standard output or to the file of `--csv`. The
`[INFO]`, `[WARN]` and `[FAIL]` lines and the summary go to the standard
error.

### 6.2 Options

Each option with a value takes the form `--name value` or `--name=value`.

| Option | Effect |
|--------|--------|
| `--part <name>` | The part to run: `spmv` or `spgemm`. Required. |
| `--variant <name[,name...]>` | The variants to run. Default: all variants of the part. |
| `--mode <seq\|kokkos\|all>` | The forms to run. Default: `all`. |
| `--backend <auto\|Serial\|OpenMP\|Cuda>` | The Kokkos backend of the form `kokkos`. Default: `auto` (section 6.3). |
| `--threads <1..4096>` | The number of CPU threads of the form `kokkos` (section 6.3). |
| `--graph <file>` | A graph file (`.mtx` or `.csrbin`). Without `--graph` and `--generator`, the part runs its small cases (section 7). |
| `--generator <name[:key=int,...]>` | A generated graph in place of a file (section 8.4). |
| `--reference <file>` | The reference data file. Default: the `.ref` file next to the graph file. Only with `--graph` or `--generator`. |
| `--seed <n>` | The one seed of the run. Default: 1. Only with `--graph` or `--generator`. |
| `--case <key>` | Only the cases whose key is `<key>` or starts with `<key>/`. Default: all cases. |
| `--param <name=value>` | A parameter of the part. The parts of this version have no parameter, so this option is a wrong use now. |
| `--repetitions <1..1000>` | The number of timed repetitions. Default: 3. |
| `--timeout <seconds>` | The time limit of each worker, at most 86400 s. Default: 600 s. |
| `--csv <file>` | Append the rows to this file. Default: the standard output. |
| `--result-dir <folder>` | Write the full result of each variant, form and case into a text file in this folder. The folder must exist. |
| `--list` | Show the registered variants (`<part> <variant> <forms>`) and stop. |
| `--version` | Show the build data and stop. |
| `--help` | Show the help, the generators and the variants, and stop. |

`--seed` and `--reference` are a wrong use for the small cases, because the
small cases have fixed inputs.

### 6.3 Backend and threads

- `--backend auto` is `Cuda` in a `gpu-release` build. In the host builds it
  is `OpenMP`. Thus, in a `gpu-release` build, the form `kokkos` runs on the
  GPU unless you give `--backend OpenMP` or `--backend Serial`.
- A `gpu-release` program needs a GPU for each form, also for `--backend
  OpenMP` and for `--mode seq`. Without a GPU, use a `host-release` build.
- Without `--threads`, the runner uses `OMP_NUM_THREADS` if you set it.
  Otherwise it uses the CPU share of the container if this share is smaller
  than the number of CPUs. On bwJupyter this gives 8 threads, although
  `nproc` shows 128. Without a share, Kokkos decides. (`--help` says only
  "Kokkos decides".)
- If `--threads` is larger than the number of CPUs that you can use, the
  runner prints a line such as `[WARN] 200 threads requested, 14 available`.

### 6.4 Time limit

The time limit of `--timeout` applies to one worker. It covers the read of
the graph and all cases and repetitions of one variant in one form. A worker
that does not end in time gets `fail` rows with the failure `timeout`. On a
large graph or with many repetitions, give a larger `--timeout`.

### 6.5 Messages and repeat lines

For the first failed run of a case, the runner prints a `[FAIL]` line and an
`[INFO] repeat:` line. It does this for at most 20 cases. For example:

```text
[FAIL] spmv main seq wide/plus-times/none: K1.2: case wide/plus-times/none, row 0: expected 1524, calculated 0.5
[INFO] repeat: runner --part spmv --variant main --mode seq --case wide/plus-times/none --repetitions 1
```

`K1.2` is the name of the check that failed (`K1.x` for K1, `K2.x` for
K2). The repeat line gives the options that run only this case again. It shows
the program and the graph file without their folders. Add the folders
before you run the line. The repeat line has no `--csv`, no `--result-dir`
and no `--timeout`. Add them again if you need them.

The summary at the end lists the errors and the warnings. Its last lines
count the runs, for example `Runs: 2 total, 0 passed, 2 failed, 0 skipped`.
A `skip` row is not a passed run, so the summary also shows a `[WARN]` line
for it.

### 6.6 Exit codes

| Exit code | Meaning |
|-----------|---------|
| 0 | No run failed and no `[FAIL]` line occurred. `skip` rows and warnings are possible. |
| 1 | A run failed, a `[FAIL]` line occurred, an input could not be read, or the runner was interrupted. |
| 2 | A wrong use: an unknown option, part or variant, or a wrong combination of options. |
| 3 | An environment failure: the build has no such backend, Kokkos did not start, no GPU was found, or a worker did not start. |

### 6.7 Debugging

The option `--worker` runs one variant in one form in the runner process
itself, without a worker process. Use it in a debugger. It needs one
variant and `--mode seq` or `--mode kokkos`:

```sh
build/host-debug/runner --worker --part spmv --variant main --mode seq \
  --case wide/plus-times/none --repetitions 1
```

## 7. The small cases

Without `--graph` and `--generator`, a part runs its small cases. They have
fixed inputs and the full expected result, so a failure names the first
wrong row or entry.

| Part | Cases in the form `seq` | Cases in the form `kokkos` |
|------|-------------------------|----------------------------|
| `spmv` | 95 | 95 |
| `spgemm` | 63 (27 without a mask, 36 with a mask) | 36 (with a mask) |

### 7.1 Keys

The key of a small case has the form `<matrix>/<semiring>/<mask>`, for
example `wide/plus-times/random`. `--case` selects the key or each key that
starts with `<key>/`. Thus `--case wide` and `--case wide/plus-times` both
work. `--case plus-times` does not select a small case, because the key
starts with the matrix.

| Part | Matrices | Masks |
|------|----------|-------|
| `spmv` | `unsymmetric`, `wide`, `tall`, `no-rows`, `no-columns`, `empty-rows`, `one-entry`, `long-row` | `none`, `random`, `ones`, `zeros`, `values` |
| `spgemm` | `rect`, `square`, `empty-rows`, `one-entry`, `no-rows`, `no-inner`, `no-columns`, `long-row`, `hub` | `none`, `random`, `ones`, `zeros`, `a` (the pattern of `A`) |

### 7.2 The case files

The case files are in the framework sources of your build folder:

```text
build/<preset>/_deps/sagmal-src/tests/data/cases/spmv/
build/<preset>/_deps/sagmal-src/tests/data/cases/spgemm/
```

Each folder has the index `cases.txt` and one folder for each matrix:

| File | Content |
|------|---------|
| `<matrix>/<matrix>.mtx` | The matrix `A` (Matrix Market, indices from 1). |
| `<matrix>/<matrix>-b.mtx` | K2 only: the matrix `B`. Without this file, `B` is `A`. |
| `<matrix>/mask-<mask>.txt` | The mask. |
| `<matrix>/<semiring>/x.txt` | K1 only: the vector `x`. |
| `<matrix>/<semiring>/<mask>.expected.txt` | The expected result. |

The vector files start with the line `sagmal-vector 1 <kind> <length>`.
Then one line `<index> <value>` follows for each entry, with indices from 0.
The K2 files start with `sagmal-matrix 1 <kind> <rows> <cols>`. Then one
line follows for each entry, with indices from 0 and in ascending order.
The line is `<row> <column> <value>`, or `<row> <column>` in a mask file
(kind `pattern`).

In an expected file, a `.` in place of a value marks an entry that your
kernel must not write. An example is a K1 row with the mask value 0.

Before the call, the framework fills each output with a value that no
correct kernel gives. If a message shows this value, your kernel did not
write the entry. For `plus-times` this value is `0.5`. Thus `expected 1524,
calculated 0.5` means that your kernel did not write row 0.

### 7.3 Result files

`--result-dir <folder>` writes the full result of each run into a file in
this folder. The folder must exist. The file has the format of the expected
files, so `diff` shows each wrong entry:

```sh
mkdir -p results
build/host-release/runner --part spmv --mode seq \
  --case wide/plus-times/none --repetitions 1 --result-dir results
```

The file name is
`<part>.<variant>.<form>.<input>.<key>.txt`. The form is `seq` or
`kokkos-<backend>`. The input is `small`, the graph name or the generator
name. The `/` of the key becomes `.`. The example above writes
`results/spmv.main.seq.small.wide.plus-times.none.txt`.

A result file of a large graph can be very large. A masked K2 result on
`com-LiveJournal` is about 1.6 GB of text (estimate), and a result without
a mask is larger. Use `--result-dir` with `--case`, on the small cases or on
a small graph.

### 7.4 Why an empty skeleton passes some cases

The skeleton writes nothing. Some cases expect no written entry, for
example the mask `zeros` or a matrix without rows. The skeleton passes these
cases: 15 of the 95 K1 cases and 9 of the 63 sequential K2 cases. All other
cases fail until you write the kernels.

## 8. The graph suite

### 8.1 The ten graphs

The graph suite has ten graphs of the SuiteSparse Matrix Collection. Each
graph is undirected and connected (its largest component), and it has no
values.

| Group | Graphs |
|-------|--------|
| `medium` | `roadNet-CA`, `delaunay_n20`, `rgg_n_2_20_s0`, `coPapersDBLP`, `kron_g500-logn16` |
| `large` | `italy_osm`, `delaunay_n22`, `rgg_n_2_22_s0`, `com-LiveJournal`, `kron_g500-logn18` |

On bwJupyter, the suite is in the shared folder of the course profile. You
can read it, but you cannot write there:

```text
/home/jovyan/work/__shared/suite/medium/<name>.csrbin
/home/jovyan/work/__shared/suite/large/<name>.csrbin
```

Give the graph file with `--graph`. The file `SHA256SUMS` in the folder
`suite` lists the hashes of all files.

Use the graphs in their folders. Do not copy them. The name of the last
folder gives the group. A copy of a `large` graph in another folder gets the
plan of a `medium` graph (section 8.2), and it also takes your storage.

### 8.2 The cases on a graph

- **K1** runs ten cases: each of the five test semirings with the masks
  `none` and `random`. The key is `<semiring>/<mask>`, for example
  `plus-times/none`. All ten run in both forms.
- **K2** runs four cases. The masked cases `plus-times/a` and `plus-pair/a`
  calculate `A ⊗ A` with the mask `A`. They run in both forms. The cases
  without a mask, `plus-second/none` and `plus-pair/none`, calculate
  `R ⊗ A`. `R` has one row for each group of four vertices. They run in the
  form `seq` only.
- On a graph in the folder `large`, the form `seq` of K2 runs only the cases
  without a mask.

On a graph, `--case plus-times` selects all cases of this semiring.

### 8.3 Reference data and seeds

The framework makes the random inputs of the cases on a graph from the seed
of `--seed`. Examples are the vector `x` and the mask of K1. The same seed
gives the same inputs.

The file `<name>.ref` next to each suite graph holds hashes of the expected
results for the seed 1. The runner finds it. On a graph, the check divides
the rows into a fixed number of blocks and compares one hash for each block.
A failure names the first wrong block of rows and the seed, for example
`block 0 (rows 0 to 30577): expected block hash ..., calculated ...; seed
1`. On a small graph, the first blocks can be empty, so the first wrong
block can have a number larger than 0.

The result check of a case gets `skip` in these situations:

- You give another seed. The message is `the reference data is for seed 1;
  this run uses seed 2; use --reference`.
- The graph has no `.ref` file, for example a generated graph. The message
  is `no reference data for this graph`.
- The `.ref` file does not belong to this framework version, for example an
  old copy after an update. The message starts with `the reference data
  does not fit the inputs of this framework version`. Use the `.ref` files
  of the shared folder.

The time measurement of a `skip` run is still valid. The exit code is 0, and
the summary shows a `[WARN]` line.

### 8.4 Generated graphs

`--generator` makes a graph in place of a file. `runner --help` lists all
generators and their keys:

| Generator | Keys |
|-----------|------|
| `empty` | `n` |
| `path` | `n` |
| `cycle` | `n` |
| `star` | `n` |
| `complete` | `n` (at most 4096) |
| `grid` | `rows`, `cols` |
| `cliques` | `count`, `size`, `isolated` |
| `gnm` | `n`, `m` |
| `gnm-directed` | `n`, `m` |
| `rmat` | `scale` (at most 20), `edge_factor`, `a`, `b`, `c` |

Each generator also has the key `permute` (0 or 1). For example, this call
runs K1 on a grid of one million vertices:

```sh
build/host-release/runner --part spmv --mode kokkos \
  --generator grid:rows=1000,cols=1000 --repetitions 3
```

A generated graph has no `.ref` file, so its result checks get `skip`.

## 9. The CSV output

### 9.1 Files

Each part has its own columns. Thus use one CSV file for each part.
`--csv <file>` appends the rows only to a file with the same header. For
another header, the runner stops with `[FAIL] <file>:1: the header differs
from the columns of this run; use another file`. Without `--csv`, the rows
go to the standard output.

The files use the CSV format of RFC 4180. A comma separates the fields, and
each line ends with CRLF (the two characters carriage return and line
feed). The text is UTF-8. Each number has at most 17 significant digits:
the runner writes the shortest text that gives the same `double` value. An
empty field means "does not apply". A row contains no path, no host name
and no user name.

### 9.2 Columns

The 28 common columns:

| Column | Content |
|--------|---------|
| `schema` | The version of the CSV format. |
| `framework_version`, `framework_commit` | The framework version and its commit. |
| `part`, `variant` | The part and the variant. |
| `mode` | The form: `seq` or `kokkos`. |
| `backend` | `none` for `seq`; `Serial`, `OpenMP` or `Cuda` for `kokkos`. |
| `threads` | The real number of CPU threads. Empty for `seq` and `Cuda`. |
| `device` | The GPU name for `Cuda`, for example `NVIDIA L40S`. |
| `cpu`, `compiler`, `build_type`, `kokkos_version` | The build and the computer. |
| `graph` | The file name of the graph without its folder, or the name of the generator. |
| `graph_source`, `graph_params` | `file` or `generator`. For a generator, `graph_params` holds its keys, for example `rows=10,cols=10,permute=0`. |
| `graph_hash`, `vertices`, `entries` | The hash and the size of the graph. |
| `seed` | The seed of the run. |
| `repetition` | The number of the repetition, from 0. Each repetition has its own row. |
| `status` | `ok`, `fail` or `skip`. |
| `failure` | For `fail`: `wrong_result`, `exception`, `crash` or `timeout`. Empty for `ok`. |
| `message` | The reason of a `fail` or a `skip`. |
| `time_s` | The time of the kernel call in seconds (section 9.3). |
| `transfer_in_s`, `transfer_out_s` | The copy of the inputs to the backend and of the result back, in seconds. |
| `kernel_time_s` | Empty for K1 and K2. It is for the graph algorithms. |

`ok` means that your function ended and that the check accepted the result.
`fail` and `skip` are not passed runs.

The columns of the parts follow the common columns:

| Part | Columns |
|------|---------|
| `spmv` | `p_semiring`, `p_mask`, `p_input`, `extra` |
| `spgemm` | `p_semiring`, `p_mask`, `p_input`, `q_products`, `q_result_entries`, `extra` |

- `p_semiring` and `p_mask` are the test semiring and the mask of the case.
- `p_input` is `small` for a small case and `graph` on a graph.
- `q_products` is the number of products of the case, and
  `q_result_entries` the number of entries of the result. The runner fills
  them only in `ok` rows.

### 9.3 What `time_s` measures

`time_s` starts just before the call of your function. At that time, the
inputs are already in the memory of the backend. It stops after the return
and after `Kokkos::fence()`. It does not include the read of the graph, the
transfers and the check. The time of a GPU run with the transfers is
`time_s + transfer_in_s + transfer_out_s`.

The task sheet says how to report the repetitions.

### 9.4 The rows in Python

The Python module `csv` reads the files directly. Open the file with
`newline=""`:

```python
import csv

with open("k1.csv", newline="") as f:
    for row in csv.DictReader(f):
        print(row["p_semiring"], row["p_mask"], row["status"], row["time_s"])
```

The course image has Python 3, but not NumPy and not pandas. The tools
`awk`, `cut` and `grep` see the CR at the end of each line. Remove it first,
for example with `tr -d '\r'`. If you keep a CSV file in git, add the line
`*.csv -text` to `.gitattributes`.

## 10. bwJupyter

### 10.1 The course profile

The course profile uses the public image
`ghcr.io/mkirilin/sagmal-course:0.1.0`. It contains GCC 12, CUDA 12.2,
CMake, Ninja, git, LAPACK and BLAS, and Kokkos 5.2.2 with Kokkos Kernels
5.2.2. Kokkos is there two times: without and with the backend `Cuda`. The
environment variables `SAGMAL_KOKKOS_HOST_ROOT` and
`SAGMAL_KOKKOS_CUDA_ROOT` point to the two installs, so the build finds them.
Use the course profile, because other profiles do not have these tools. The
licence texts of the packages of the image are in `/opt/sagmal/licenses`.

### 10.2 Storage

- Only `/home/jovyan/work` (`~/work`) stays after a restart of the server.
  A restart deletes all other folders, also `~/.ssh` and `~/.gitconfig`.
- You have 2 GB of storage there.
- Keep your repository, your SSH key, your build folders and your CSV files
  in `~/work`.
- A `gpu-release` or `host-release` build folder in the image needs about
  10 MB. A `host-sanitize` build folder needs about 200 MB.
- Delete result files after use. The command
  `du -sh --exclude=__shared ~/work` shows the size of your files.

[QUICKSTART.md](QUICKSTART.md), step 3, shows how to keep your SSH key in
`~/work`.

### 10.3 CPU

A container gets the CPU time of 8 CPUs, although `nproc` shows 128. Thus
the runner uses 8 threads by default (section 6.3). Other users share the
node, so the times change from run to run. Use several repetitions.

### 10.4 GPU

- Start the server with a GPU for the form `kokkos` with `Cuda`. Without a
  GPU, a `gpu-release` program does not start. It can stop with `error while
  loading shared libraries: libcuda.so.1` or with `no GPU found`. Use a
  `host-release` build in such a session.
- Users share the NVIDIA L40S in time slices. Thus GPU times change from run
  to run. Use several repetitions.
- bwJupyter asks that teaching work uses 6 GB of GPU memory or less. The
  reference K2 of the course team needed 5889 MiB on `com-LiveJournal`,
  near this limit. Plan the memory of your K2 for this graph: make it need
  no more GPU memory than the reference.

### 10.5 Terminal

The terminal of bwJupyter cuts a paste after about 500 bytes. Paste one
short block of commands at a time.

### 10.6 Sanitizers

With GCC 12, a sanitizer build can stop at random with
`AddressSanitizer:DEADLYSIGNAL` and no error report. This comes from GCC 12
and the address randomization of the host, not from your code. Run the
program again. On a computer where you can change it, the command `setarch
"$(uname -m)" -R <program>` turns the address randomization off.

## 11. Your own computer

### 11.1 Requirements

- Linux or WSL2.
- A C++20 compiler: GCC 10.4 or newer, or Clang 14 or newer. Clang 14
  works with the C++ library of GCC 12, but not with the library of GCC 14.
  With Clang, also install its OpenMP runtime (on Ubuntu, `libomp-dev`).
- CMake 3.24 or newer, Ninja and git.
- LAPACK and BLAS, for Kokkos Kernels. On Ubuntu, install `liblapack-dev`.
  The functions must have the names of gfortran: lower case with one
  underscore at the end. If CMake finds no such LAPACK, the configuration
  stops with a message that names this package.
- Network access for the first configure.
- Disk space: with CMake 3.28 or newer and GCC 14 or newer, a build folder
  needs about 160 MB, because CMake also writes scan files for C++
  modules.

### 11.2 Kokkos

On your own computer, use the presets `host-release`, `host-debug` and
`host-sanitize`. The preset `gpu-release` needs the installed Kokkos with
`Cuda` of the course image.

If the build finds no installed Kokkos 5.2.2, it downloads Kokkos and Kokkos
Kernels 5.2.2. It then builds them one time in each build folder. This takes
a long time and much disk space.

To build Kokkos only one time, install it with the script of the framework.
Then tell the build where it is:

```sh
cmake -DPREFIX=$HOME/sagmal-kokkos -DBACKENDS="SERIAL;OPENMP" \
  -P build/host-release/_deps/sagmal-src/cmake/install_kokkos.cmake
export SAGMAL_KOKKOS_HOST_ROOT=$HOME/sagmal-kokkos
```

The script needs a configured build folder (here `host-release`), because
it is in the framework sources. Configure the other build folders after the
`export`.

Add the `export` line to `~/.bashrc`, so that each new shell has it.
Without the variable, a new configuration downloads and builds Kokkos
again.

### 11.3 The graph suite on your own computer

You can make the ten graphs of the suite on your own computer. This needs
the converter `sagmal_convert` of the framework. Your build makes it only
with the option `SAGMAL_BUILD_TOOLS=ON`:

```sh
cmake --preset host-release -DSAGMAL_BUILD_TOOLS=ON
cmake --build --preset host-release -j 4
```

Then run the script `fetch_suite.cmake`. It downloads about 520 MB, checks
the SHA-256 hash of each archive and converts each graph:

```sh
F=build/host-release/_deps
cmake -DDEST=$HOME/suite -DWORK=$HOME/suite-downloads \
  -DCONVERT=$F/sagmal-build/tools/sagmal_convert \
  -P $F/sagmal-src/tools/fetch_suite.cmake
```

The script makes `$HOME/suite/medium/` and `$HOME/suite/large/`. It does
not make the `.ref` files. Without them, the result checks on these graphs
get `skip`, but the times are valid.

`sagmal_convert [--values] <input.mtx> <output.csrbin>` also converts other
Matrix Market files. `sagmal_convert --help` describes it.

## 12. Licence and notes

The framework has the MIT licence, see `LICENSE`.

Comments in the framework code cite the design documents of the course team,
for example with section numbers. These documents are not public. This
README, the skeleton comments and the comments of the headers in
`include/sagmal/` give all that you need.
