// The typed driver of K2 (docs/architecture.md, 15.2.3, 15.2.5 and 15.5): it
// makes the inputs of each run, calls the stated forms of the kernel with
// each test semiring and each backend of the build, checks the result and
// writes the full result (15.6.5).

#pragma once

#include <Kokkos_Core.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/timing.hpp"
#include "sagmal/core/internal/vector_file.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/device/device.hpp"
#include "sagmal/device/internal/session.hpp"
#include "sagmal/device/internal/transfer.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"
#include "sagmal/kernels/internal/spgemm_check.hpp"
#include "sagmal/kernels/internal/spgemm_prepare.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"
#include "sagmal/kernels/internal/value_words.hpp"
#include "sagmal/kernels/semiring.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/registry.hpp"
#include "sagmal/registry/internal/result_file.hpp"

namespace sagmal::spgemm {

// The test semiring types, in the order of test_semirings() (15.2.3). The
// driver calls the semiring of a case with for_type_at<TestSemiringTypes>.
using TestSemiringTypes = std::tuple<PlusTimes<double>, PlusPair<std::int64_t>, PlusSecond<double>>;

static_assert(std::tuple_size_v<TestSemiringTypes> == test_semiring_count,
              "one test semiring type for each descriptor of spgemm_semirings.hpp");

namespace detail {

// The sentinel of 15.2.5 (DC9.1-14): the value of the prefill word of the
// descriptor, 0.5 or INT64_MIN.
template <class V>
[[nodiscard]] V sentinel(const TestSemiringInfo& semiring) noexcept {
  return kernels::ValueTraits<V>::read(&semiring.prefill_word);
}

// The result of the call of one run.
template <class V>
struct CallResult {
  std::vector<V> c;      // with a mask: one value for each entry of M
  bool c_ready = false;  // c holds nnz(M) values (step 1 ended)
  CsrResult<V> r;        // without a mask: the result of the kernel
  KernelRecord record;
  bool returned = false;  // the variant returned (no exception)
};

// The mask of a masked case. The preparation sets it for each case with a
// mask; a case without one is an error of the framework.
[[nodiscard]] inline CsrView<pattern_t> mask_of(const PreparedCase& c) {
  if (!c.mask.has_value()) {
    throw std::logic_error("spgemm: a masked run of a case without a mask");
  }
  return *c.mask;
}

// One run of the sequential form with a mask (15.5.2): c = nnz(M)
// sentinels, then the call.
template <class K, class S>
void call_seq_masked(const WorkerContext& context, const PreparedCase& c,
                     CallResult<typename S::value_type>& result, RunOutcome& outcome) {
  using A = typename S::a_type;
  using B = typename S::x_type;
  using V = typename S::value_type;
  const CsrView<pattern_t> m = mask_of(c);
  CsrView<A> a;
  CsrView<B> b;
  if (!run_phase(outcome, Phase::inputs, [&] {
        a = kernels::view_as<A>(c.a);
        b = kernels::view_as<B>(c.b);
        result.c.assign(static_cast<std::size_t>(m.entries()), sentinel<V>(*c.semiring));
        result.c_ready = true;
      })) {
    return;
  }
  timed_call(context, result.record, outcome, result.returned,
             [&] { K::template seq_masked<S>(a, b, m, std::span<V>(result.c)); });
}

// One run of the sequential form without a mask (15.5.2). The allocation of
// the result is inside time_s; the clock stops at the return.
template <class K, class S>
void call_seq(const WorkerContext& context, const PreparedCase& c,
              CallResult<typename S::value_type>& result, RunOutcome& outcome) {
  using A = typename S::a_type;
  using B = typename S::x_type;
  CsrView<A> a;
  CsrView<B> b;
  if (!run_phase(outcome, Phase::inputs, [&] {
        a = kernels::view_as<A>(c.a);
        b = kernels::view_as<B>(c.b);
      })) {
    return;
  }
  timed_call(context, result.record, outcome, result.returned,
             [&] { result.r = K::template seq<S>(a, b); });
}

// One device copy of a host matrix of a case (15.5.3; DC9.1-7): with its
// values if one side reads them, else its pattern. A side without values
// gets pattern_view of the same copy.
template <class Space>
class DeviceCopy {
 public:
  DeviceCopy(const Space& exec, const CsrView<weight_t>& host, bool values) {
    if (values) {
      values_.emplace(exec, host);
    } else {
      pattern_.emplace(exec, pattern_view(host));
    }
  }

  template <class T>
  [[nodiscard]] DeviceCsr<T, Space> as() const {
    if constexpr (std::is_same_v<T, pattern_t>) {
      if (values_.has_value()) {
        return pattern_view(values_->view());
      }
      if (!pattern_.has_value()) {
        throw std::logic_error("spgemm: a device copy without a matrix");
      }
      return pattern_->view();
    } else {
      static_assert(std::is_same_v<T, weight_t>, "a test semiring reads double matrix values");
      if (!values_.has_value()) {
        throw std::logic_error("spgemm: a device copy without values for a side that reads them");
      }
      return values_->view();
    }
  }

 private:
  std::optional<DeviceMatrix<weight_t, Space>> values_;
  std::optional<DeviceMatrix<pattern_t, Space>> pattern_;
};

// The device inputs of a masked run (15.5.3; DC9.1-7): one device copy of
// each distinct host matrix. The flags b_is_a and mask_is_a say which sides
// are one matrix; the inputs never compare contents. The driver and the
// reference data tool of the course staff both use this rule.
template <class S, class Space>
class DeviceInputs {
  using A = typename S::a_type;
  using B = typename S::x_type;
  static constexpr bool a_reads = !std::is_same_v<A, pattern_t>;
  static constexpr bool b_reads = !std::is_same_v<B, pattern_t>;

 public:
  DeviceInputs(const Space& exec, const CsrView<weight_t>& a, const CsrView<weight_t>& b,
               const CsrView<pattern_t>& mask, bool b_is_a, bool mask_is_a)
      : a_copy_(exec, a, a_reads || (b_is_a && b_reads)) {
    if (!b_is_a) {
      b_copy_.emplace(exec, b, b_reads);
    }
    if (!mask_is_a) {
      m_copy_.emplace(exec, mask);
    }
    a_ = a_copy_.template as<A>();
    b_ = (b_is_a ? a_copy_ : *b_copy_).template as<B>();
    m_ = mask_is_a ? a_copy_.template as<pattern_t>() : m_copy_->view();
  }

  [[nodiscard]] const DeviceCsr<A, Space>& a() const noexcept { return a_; }
  [[nodiscard]] const DeviceCsr<B, Space>& b() const noexcept { return b_; }
  [[nodiscard]] const DeviceCsr<pattern_t, Space>& mask() const noexcept { return m_; }

 private:
  DeviceCopy<Space> a_copy_;
  std::optional<DeviceCopy<Space>> b_copy_;
  std::optional<DeviceMatrix<pattern_t, Space>> m_copy_;
  DeviceCsr<A, Space> a_;
  DeviceCsr<B, Space> b_;
  DeviceCsr<pattern_t, Space> m_;
};

// One run of the Kokkos form on the backend of the row (15.5.2, steps 1 to
// 3): c = nnz(M) sentinels; one device copy of each distinct host matrix and
// of c (transfer_in_s); the call; the copy of c back (transfer_out_s).
template <class K, class S>
void call_kokkos_masked(const WorkerContext& context, const PreparedCase& c,
                        CallResult<typename S::value_type>& result, RunOutcome& outcome) {
  using V = typename S::value_type;
  const CsrView<pattern_t> m = mask_of(c);
  if (!run_phase(outcome, Phase::inputs, [&] {
        result.c.assign(static_cast<std::size_t>(m.entries()), sentinel<V>(*c.semiring));
        result.c_ready = true;
      })) {
    return;
  }
  for_backend(context.row.backend, [&]<class Space>() {
    const Space exec;
    std::optional<DeviceInputs<S, Space>> inputs;
    Kokkos::View<V*, Space> c_device;
    const std::chrono::nanoseconds in_start = context.clock.now();
    if (!run_phase(outcome, Phase::inputs, [&] {
          inputs.emplace(exec, c.a, c.b, m, c.b_is_a, c.mask_is_a);
          c_device = to_device(exec, std::span<const V>(result.c));
        })) {
      return;
    }
    outcome.transfer_in_s = seconds(context.clock.now() - in_start);

    timed_call(context, result.record, outcome, result.returned, [&] {
      K::template kokkos_masked<S, Space>(exec, inputs->a(), inputs->b(), inputs->mask(), c_device);
      exec.fence("sagmal::spgemm call");
    });
    if (!result.returned) {
      return;
    }

    const std::chrono::nanoseconds out_start = context.clock.now();
    if (!run_phase(outcome, Phase::transfer,
                   [&] { to_host(exec, c_device, std::span<V>(result.c)); })) {
      result.returned = false;
      return;
    }
    outcome.transfer_out_s = seconds(context.clock.now() - out_start);
  });
}

// The measures of an ok row (15.3.6): q_products and q_result_entries. A
// row that is not ok keeps both fields empty (13.7).
inline void set_measures(RunOutcome& outcome, const PreparedCase& c, offset_t result_entries) {
  if (outcome.status != Status::ok) {
    return;
  }
  outcome.measures = {c.products.has_value() ? CsvField{*c.products} : CsvField{},
                      CsvField{result_entries}};
}

// The verdict of the check phase into the outcome.
inline void take_verdict(RunOutcome& outcome, Verdict& verdict) {
  outcome.status = verdict.status;
  outcome.failure = verdict.failure;
  outcome.message = std::move(verdict.message);
}

// A run with a mask (15.5.2): the call, the words of c, the check, the full
// result. An entry that still holds the sentinel shows '.' in the file
// (15.6.5).
template <class K, class S>
RunOutcome run_masked(const WorkerContext& context, const PreparedCase& c,
                      const kernels::CaseLabel& label, const PlannedRun& run,
                      ResultFileChoice& file_choice) {
  using V = typename S::value_type;
  RunOutcome outcome;
  outcome.input = c.input;
  CallResult<V> result;
  // Only the stated forms are instantiated (10.9).
  if (context.row.mode == Mode::seq) {
    if constexpr (has_seq(K::forms)) {
      call_seq_masked<K, S>(context, c, result, outcome);
    }
  } else {
    if constexpr (has_kokkos(K::forms)) {
      call_kokkos_masked<K, S>(context, c, result, outcome);
    }
  }

  const CsrView<pattern_t> m = mask_of(c);
  std::vector<std::uint64_t> words;
  if (result.c_ready) {
    words = kernels::to_words<V>(std::span<const V>(result.c));
    std::vector<V>().swap(result.c);  // the words take the place of c (15.5.4)
  }
  if (result.returned) {
    Verdict verdict;
    if (run_phase(outcome, Phase::check, [&] {
          verdict = check_masked(*c.semiring, MaskedRun{m, words, result.record.calls}, c.expected,
                                 label);
        })) {
      take_verdict(outcome, verdict);
    }
  }
  set_measures(outcome, c, m.entries());

  // The full result, outside all measured times (13.23, 15.6.5).
  const bool failed = outcome.status == Status::fail;
  if (context.options.result_dir.has_value() && result.c_ready &&
      file_choice.wanted(run.repetition, failed)) {
    std::vector<std::uint8_t> kept(words.size(), 0);
    for (std::size_t k = 0; k < words.size(); ++k) {
      kept[k] = words[k] == c.semiring->prefill_word ? 1 : 0;
    }
    const std::string name = result_file_name(context, c.result_input, run.the_case->key);
    // A failure already sent its one error message, and the row keeps its
    // verdict (13.23), so the result is not needed here.
    static_cast<void>(
        write_result_file(context.result_files, context.sink, *context.options.result_dir, name,
                          MatrixView{kernels::vector_kind_of(c.semiring->kind), m.rows, m.cols,
                                     m.row_ptr, m.col_idx, words, kept}));
    file_choice.written(failed);
  }
  return outcome;
}

// A run without a mask (15.5.2): the call, the words of the result, the
// check with the sort of the rows, the full result with the sorted rows. A
// result that fails K2.1 has no usable rows: no file and one warning
// (15.6.5).
template <class K, class S>
RunOutcome run_unmasked(const WorkerContext& context, const PreparedCase& c,
                        const kernels::CaseLabel& label, const PlannedRun& run,
                        ResultFileChoice& file_choice) {
  using V = typename S::value_type;
  if (context.row.mode != Mode::seq) {
    // The plan of the form kokkos has no case without a mask (15.3.5).
    throw std::logic_error("spgemm: the case '" + run.the_case->key +
                           "' without a mask in the form kokkos");
  }
  RunOutcome outcome;
  outcome.input = c.input;
  CallResult<V> result;
  if constexpr (has_seq(K::forms)) {
    call_seq<K, S>(context, c, result, outcome);
  }

  CsrWords words;
  Structure structure = Structure::not_checked;
  if (result.returned) {
    Verdict verdict;
    if (run_phase(outcome, Phase::check, [&] {
          // The arrays move from the result; the values become words, and
          // the values are freed before the check (15.4.5).
          words.rows = result.r.rows;
          words.cols = result.r.cols;
          words.row_ptr = std::move(result.r.row_ptr);
          words.col_idx = std::move(result.r.col_idx);
          words.words = kernels::to_words<V>(std::span<const V>(result.r.values));
          std::vector<V>().swap(result.r.values);
          UnmaskedRun checked{c.a.rows, c.b.cols, &words, result.record.calls};
          verdict = check_unmasked(*c.semiring, checked, c.expected, label);
          structure = checked.structure;
        })) {
      take_verdict(outcome, verdict);
    }
  }
  set_measures(outcome, c, static_cast<offset_t>(words.col_idx.size()));

  // The full result, outside all measured times (13.23, 15.6.5).
  const bool failed = outcome.status == Status::fail;
  if (context.options.result_dir.has_value() && structure != Structure::not_checked &&
      file_choice.wanted(run.repetition, failed)) {
    if (structure == Structure::sorted) {
      const std::string name = result_file_name(context, c.result_input, run.the_case->key);
      static_cast<void>(write_result_file(context.result_files, context.sink,
                                          *context.options.result_dir, name,
                                          MatrixView{kernels::vector_kind_of(c.semiring->kind),
                                                     words.rows,
                                                     words.cols,
                                                     words.row_ptr,
                                                     words.col_idx,
                                                     words.words,
                                                     {}}));
    } else {
      context.sink.warning("no result file for case " + run.the_case->key +
                           ": the result fails K2.1");
    }
    file_choice.written(failed);
  }
  return outcome;
}

}  // namespace detail

// The run function of a VariantEntry of the part "spgemm" (15.5.2). The
// worker started Kokkos for the form kokkos before. The driver prepares the
// inputs, sends the identity and does each run of the plan of its form
// (15.3.5, 15.5.1). InputError and IoError of the preparation leave it
// before the first run.
template <class K>
void run_spgemm(WorkerContext& context) {
  const PreparedInput input = prepare_spgemm(context);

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
  std::vector<ResultFileChoice> files(input.cases.size());
  run_plan(local, input.plan, [&](const PlannedRun& run) {
    const auto index = static_cast<std::size_t>(run.the_case - input.cases.data());
    const PreparedCase& c = input.prepared[index];
    RunOutcome outcome;
    const bool stated = local.row.mode == Mode::seq ? has_seq(K::forms) : has_kokkos(K::forms);
    if (!stated) {
      // A form that the variant does not state (10.9). The supervisor writes
      // these skip rows and the worker refuses the form, so only a direct
      // call of the driver gets here.
      outcome.status = Status::skip;
      outcome.message = form_not_supplied_message(local.row.mode);
      outcome.input = c.input;
      return outcome;
    }
    const kernels::CaseLabel label{run.the_case->key, input.seed, input.small_cases};
    for_type_at<TestSemiringTypes>(c.semiring_index, [&]<class S>() {
      outcome = c.mask.has_value() ? detail::run_masked<K, S>(local, c, label, run, files[index])
                                   : detail::run_unmasked<K, S>(local, c, label, run, files[index]);
    });
    return outcome;
  });
}

}  // namespace sagmal::spgemm
