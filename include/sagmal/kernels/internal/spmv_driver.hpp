// The typed driver of K1 (docs/architecture.md, 13.4): it makes the inputs of
// each case, calls the stated forms of the kernel with each test semiring and
// each backend of the build, checks the result and writes the full result.

#pragma once

#include <Kokkos_Core.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/timing.hpp"
#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/device/device.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/device/internal/transfer.hpp"
#include "sagmal/kernels/internal/spmv_check.hpp"
#include "sagmal/kernels/internal/spmv_prepare.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"
#include "sagmal/kernels/internal/value_words.hpp"
#include "sagmal/kernels/semiring.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/registry.hpp"
#include "sagmal/registry/internal/result_file.hpp"

namespace sagmal::spmv {

// The test semiring types, in the order of test_semirings() (13.14).
using TestSemiringTypes =
    std::tuple<PlusTimes<double>, PlusSecond<double>, MinSecond<index_t, 2147483647>,
               MaxSecond<Pair<std::int64_t, index_t>>, MaxWeightIndex>;

namespace detail {

// Calls f.template operator()<S>() with the test semiring at `index`. A
// one-line wrapper over for_type_at (architecture 15.1.3), because the tool
// that makes the reference data calls it.
template <class F>
void for_test_semiring(std::size_t index, F&& f) {
  for_type_at<TestSemiringTypes>(index, std::forward<F>(f));
}

// The result of the call of one run: y on the host, the kernel record.
template <class V>
struct CallResult {
  std::vector<V> y;
  KernelRecord record;
  bool returned = false;  // the variant returned (no exception)
};

// One run of the sequential form (13.4, steps 1 and 2).
template <class K, class S>
void call_seq(const WorkerContext& context, const PreparedCase& c,
              CallResult<typename S::value_type>& result, RunOutcome& outcome) {
  using A = typename S::a_type;
  using X = typename S::x_type;
  using V = typename S::value_type;
  std::vector<X> x;
  CsrView<A> a;
  if (!run_phase(outcome, Phase::inputs, [&] {
        x = from_words<X>(c.x);
        a = view_as<A>(c.matrix);
        result.y.assign(static_cast<std::size_t>(c.matrix.rows),
                        ValueTraits<V>::read(c.semiring->prefill_words.data()));
      })) {
    return;
  }
  timed_call(context, result.record, outcome, result.returned, [&] {
    K::template seq<S>(a, std::span<const X>(x), std::span<V>(result.y),
                       std::span<const mask_t>(c.mask));
  });
}

// One run of the Kokkos form on the backend of the row (13.4, steps 1 to 3).
template <class K, class S>
void call_kokkos(const WorkerContext& context, const PreparedCase& c,
                 CallResult<typename S::value_type>& result, RunOutcome& outcome) {
  using A = typename S::a_type;
  using X = typename S::x_type;
  using V = typename S::value_type;
  std::vector<X> x;
  CsrView<A> a;
  if (!run_phase(outcome, Phase::inputs, [&] {
        x = from_words<X>(c.x);
        a = view_as<A>(c.matrix);
        result.y.assign(static_cast<std::size_t>(c.matrix.rows),
                        ValueTraits<V>::read(c.semiring->prefill_words.data()));
      })) {
    return;
  }
  for_backend(context.row.backend, [&]<class Space>() {
    const Space exec;
    std::optional<DeviceMatrix<A, Space>> matrix;
    Kokkos::View<X*, Space> x_device;
    Kokkos::View<mask_t*, Space> mask_device;
    Kokkos::View<V*, Space> y_device;
    const std::chrono::nanoseconds in_start = context.clock.now();
    if (!run_phase(outcome, Phase::inputs, [&] {
          matrix.emplace(exec, a);
          x_device = to_device(exec, std::span<const X>(x));
          mask_device = to_device(exec, std::span<const mask_t>(c.mask));
          y_device = to_device(exec, std::span<const V>(result.y));
        })) {
      return;
    }
    outcome.transfer_in_s = seconds(context.clock.now() - in_start);

    timed_call(context, result.record, outcome, result.returned, [&] {
      K::template kokkos<S, Space>(exec, matrix->view(), Kokkos::View<const X*, Space>(x_device),
                                   y_device, Kokkos::View<const mask_t*, Space>(mask_device));
      exec.fence("sagmal::spmv call");
    });
    if (!result.returned) {
      return;
    }

    const std::chrono::nanoseconds out_start = context.clock.now();
    if (!run_phase(outcome, Phase::transfer,
                   [&] { to_host(exec, y_device, std::span<V>(result.y)); })) {
      result.returned = false;
      return;
    }
    outcome.transfer_out_s = seconds(context.clock.now() - out_start);
  });
}

// The full result of a run (13.23): a row with mask 0 has '.' if it still
// holds the sentinel, else its value.
inline void write_full_result(const WorkerContext& context, const PreparedCase& c,
                              const PlannedRun& run, const std::filesystem::path& result_dir,
                              std::span<const std::uint64_t> words) {
  const auto w = static_cast<std::size_t>(c.semiring->words);
  const std::size_t rows = words.size() / w;
  std::vector<std::uint8_t> kept;
  if (!c.mask.empty()) {
    kept.assign(rows, 0);
    for (std::size_t i = 0; i < rows; ++i) {
      bool sentinel = true;
      for (std::size_t k = 0; k < w; ++k) {
        sentinel = sentinel && words[(i * w) + k] == c.semiring->prefill_words[k];
      }
      kept[i] = (c.mask[i] == 0 && sentinel) ? 1 : 0;
    }
  }
  const std::string name = result_file_name(context, c.result_input, run.the_case->key);
  // A failure already sent its one fail message, and the row keeps its
  // verdict (13.23), so the result is not needed here.
  static_cast<void>(write_result_file(context.result_files, context.sink, result_dir, name,
                                      VectorView{vector_kind_of(c.semiring->kind), words, kept}));
}

// One run (13.4): fresh inputs, the call, the copy back, the check and the
// result file.
template <class K, class S>
RunOutcome run_case(const WorkerContext& context, const PreparedInput& input, const PreparedCase& c,
                    const PlannedRun& run, ResultFileChoice& file_choice) {
  using V = typename S::value_type;
  RunOutcome outcome;
  outcome.input = c.input;
  CallResult<V> result;
  // Only the stated forms are instantiated (10.9).
  if (context.row.mode == Mode::seq) {
    if constexpr (has_seq(K::forms)) {
      call_seq<K, S>(context, c, result, outcome);
    }
  } else {
    if constexpr (has_kokkos(K::forms)) {
      call_kokkos<K, S>(context, c, result, outcome);
    }
  }

  std::vector<std::uint64_t> words;
  if (!result.y.empty() || c.matrix.rows == 0) {
    words = to_words<V>(std::span<const V>(result.y));
  }
  if (result.returned) {
    Verdict verdict;
    if (run_phase(outcome, Phase::check, [&] {
          verdict =
              check_spmv(*c.semiring, CheckInput{words, c.mask, result.record.calls}, c.expected,
                         CaseLabel{run.the_case->key, input.seed, input.small_cases});
        })) {
      outcome.status = verdict.status;
      outcome.failure = verdict.failure;
      outcome.message = std::move(verdict.message);
    }
  }

  // The full result, outside all measured times (13.23).
  const bool failed = outcome.status == Status::fail;
  if (context.options.result_dir.has_value() &&
      words.size() ==
          static_cast<std::size_t>(c.matrix.rows) * static_cast<std::size_t>(c.semiring->words) &&
      file_choice.wanted(run.repetition, failed)) {
    write_full_result(context, c, run, *context.options.result_dir, words);
    file_choice.written(failed);
  }
  return outcome;
}

// A run of a form that the variant does not state (10.9). The supervisor
// writes these skip rows and the worker refuses the form, so only a direct
// call of the driver gets here.
[[nodiscard]] inline RunOutcome form_not_stated(Mode mode) {
  RunOutcome outcome;
  outcome.status = Status::skip;
  outcome.message = form_not_supplied_message(mode);
  return outcome;
}

}  // namespace detail

// The run function of a VariantEntry of the part "spmv". The worker started
// Kokkos for the form kokkos before. The driver reads the input, sends the
// identity and does each run of the plan (13.4, 13.9). InputError and IoError
// of the read leave it before the first run.
template <class K>
void run_spmv(WorkerContext& context) {
  const PreparedInput input = prepare_spmv(context);

  RowContext row = context.row;
  row.seed = input.seed;
  if (!input.small_cases) {
    row.input = input.identity;
  }
  // The worker put the threads and the device of its Kokkos session into
  // the row (13.9).
  context.sink.identity(input.identity, row.threads, row.device);

  WorkerContext local{context.options,    context.part,  context.variant,      context.graphs,
                      context.references, context.files, context.clock,        context.log,
                      context.sink,       row,           context.result_files, context.cases_dir,
                      context.session};
  const std::vector<PlannedRun> plan =
      plan_runs(input.cases, context.options.repetitions, context.row.mode);
  std::vector<ResultFileChoice> files(input.cases.size());
  run_plan(local, plan, [&](const PlannedRun& run) {
    const auto index = static_cast<std::size_t>(run.the_case - input.cases.data());
    const PreparedCase& c = input.prepared[index];
    RunOutcome outcome;
    const bool stated = local.row.mode == Mode::seq ? has_seq(K::forms) : has_kokkos(K::forms);
    if (!stated) {
      outcome = detail::form_not_stated(local.row.mode);
      outcome.input = c.input;
      return outcome;
    }
    detail::for_test_semiring(c.semiring_index, [&]<class S>() {
      outcome = detail::run_case<K, S>(local, input, c, run, files[index]);
    });
    return outcome;
  });
}

}  // namespace sagmal::spmv
