// The generators of tiny graphs (docs/decisions.md, ADR-005, point 3, and
// ADR-012, point 6).

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/normal_form.hpp"

namespace sagmal {

// One integer parameter of a generator.
struct GeneratorParameter {
  std::string_view name;
  std::int64_t min = 0;
  std::int64_t max = 0;
  std::optional<std::int64_t> default_value;  // no value: the parameter is required
  std::string_view description;
};

struct GeneratorInfo {
  std::string_view name;
  std::string_view description;
  std::span<const GeneratorParameter> parameters;  // "permute" is the last one
};

// A resolved spec: all parameters in table order, with the defaults filled
// in.
struct GeneratorSpec {
  std::string name;
  std::vector<std::pair<std::string, std::int64_t>> params;
  friend bool operator==(const GeneratorSpec& lhs, const GeneratorSpec& rhs) = default;
};

// The one table of the generators.
[[nodiscard]] std::span<const GeneratorInfo> generator_list() noexcept;
// Parses "name[:key=int,...]". Throws UsageError.
[[nodiscard]] GeneratorSpec parse_generator_spec(std::string_view text);
// "n=10,m=20,permute=0"
[[nodiscard]] std::string canonical_params(const GeneratorSpec& spec);
// "gnm:n=10,m=20,permute=0"
[[nodiscard]] std::string format_generator_spec(const GeneratorSpec& spec);
// Builds the graph in normal form. Throws std::invalid_argument for a spec
// that parse_generator_spec would refuse.
[[nodiscard]] NormalizeResult generate(const GeneratorSpec& spec, std::uint64_t seed);

}  // namespace sagmal
