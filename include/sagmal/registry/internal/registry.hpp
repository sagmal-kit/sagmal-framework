// The registry of variants (docs/architecture.md, 13.3; 10.9). The
// registration macro of an interface makes one static object that adds the
// variant before main. No Kokkos.

#pragma once

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/plan.hpp"

namespace sagmal {

struct WorkerContext;  // driver.hpp (13.4)

struct VariantEntry {
  const PartInfo* part;
  std::string_view variant;
  Forms forms;
  void (*run)(WorkerContext&);  // the typed driver of the interface
};

class Registry {
 public:
  // Never throws before main: a problem stays as text (problems()). The
  // problems are a variant name that is not names::is_variant, and a second
  // variant with the same part and name.
  void add(const VariantEntry& entry) noexcept;
  // In registration order.
  [[nodiscard]] std::span<const VariantEntry> entries() const noexcept;
  // The part of the first variant with this part name; nullptr if none.
  [[nodiscard]] const PartInfo* find_part(std::string_view name) const noexcept;
  // The variants of one part, in registration order.
  [[nodiscard]] std::vector<const VariantEntry*> variants_of(std::string_view part) const;
  // The variant of a part with this name, or nullptr.
  [[nodiscard]] const VariantEntry* find_variant(std::string_view part,
                                                 std::string_view variant) const noexcept;
  // One text for each problem, for example "two variants of part 'spmv'
  // have the name 'main'". main prints each as [FAIL] and ends with exit
  // code 1 (13.3).
  [[nodiscard]] const std::vector<std::string>& problems() const noexcept;

 private:
  std::vector<VariantEntry> entries_;
  std::vector<std::string> problems_;
};

// The registry of the program: a function-local static.
[[nodiscard]] Registry& registry() noexcept;

struct Registration {
  explicit Registration(const VariantEntry& e) noexcept;
};

// The 11 parts of the project (section 2).
inline constexpr std::array<std::string_view, 11> part_names{
    "spmv",       "spgemm",    "fastsv",          "sv", "mis2", "hem", "gauss-seidel", "rsb",
    "resistance", "triangles", "local-similarity"};

// True if the name is one of part_names.
[[nodiscard]] bool is_part_name(std::string_view name) noexcept;

// The message for a form that a variant does not state (10.9, 13.8): "the
// variant does not supply the sequential form" or "... the Kokkos form".
// The supervisor writes it into the skip rows; the worker and the drivers
// use the same text.
[[nodiscard]] std::string form_not_supplied_message(Mode mode);

}  // namespace sagmal

// A name that is unique in its translation unit, so a qualified name such as
// ns::MySpmv works in a registration macro (13.3).
#define SAGMAL_CONCAT_IMPL(a, b) a##b
#define SAGMAL_CONCAT(a, b) SAGMAL_CONCAT_IMPL(a, b)
#define SAGMAL_UNIQUE_NAME(prefix) SAGMAL_CONCAT(prefix, __COUNTER__)
