// The generators of tiny graphs (docs/architecture.md, 12.7). Each
// generator builds an entry list and calls normalize.

#include "sagmal/core/internal/generators.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {
namespace {

constexpr std::int64_t max_vertices = std::int64_t{1} << 24;
constexpr std::int64_t max_stored = std::int64_t{1} << 28;
constexpr std::int64_t max_dense = 4096;

constexpr GeneratorParameter permute_parameter{"permute", 0, 1, 0,
                                               "1: renumber the vertices in a random order"};

constexpr std::array<GeneratorParameter, 2> empty_params{
    {{"n", 0, max_vertices, std::nullopt, "number of vertices"}, permute_parameter}};
constexpr std::array<GeneratorParameter, 2> path_params{
    {{"n", 1, max_vertices, std::nullopt, "number of vertices"}, permute_parameter}};
constexpr std::array<GeneratorParameter, 2> cycle_params{
    {{"n", 3, max_vertices, std::nullopt, "number of vertices"}, permute_parameter}};
constexpr std::array<GeneratorParameter, 2> star_params{
    {{"n", 1, max_vertices, std::nullopt, "number of vertices"}, permute_parameter}};
constexpr std::array<GeneratorParameter, 2> complete_params{
    {{"n", 1, max_dense, std::nullopt, "number of vertices"}, permute_parameter}};
constexpr std::array<GeneratorParameter, 3> grid_params{
    {{"rows", 1, max_vertices, std::nullopt, "number of grid rows"},
     {"cols", 1, max_vertices, std::nullopt, "number of grid columns"},
     permute_parameter}};
constexpr std::array<GeneratorParameter, 4> cliques_params{
    {{"count", 1, max_vertices, std::nullopt, "number of cliques"},
     {"size", 1, max_dense, std::nullopt, "vertices of each clique"},
     {"isolated", 0, max_vertices, 0, "isolated vertices after the cliques"},
     permute_parameter}};
constexpr std::array<GeneratorParameter, 3> gnm_params{
    {{"n", 1, max_vertices, std::nullopt, "number of vertices"},
     {"m", 0, std::int64_t{1} << 26, std::nullopt, "number of edges"},
     permute_parameter}};
constexpr std::array<GeneratorParameter, 3> gnm_directed_params{
    {{"n", 1, max_vertices, std::nullopt, "number of vertices"},
     {"m", 0, std::int64_t{1} << 27, std::nullopt, "number of arcs"},
     permute_parameter}};
constexpr std::array<GeneratorParameter, 6> rmat_params{
    {{"scale", 1, 20, std::nullopt, "2^scale vertices"},
     {"edge_factor", 1, 64, 16, "edge_factor * 2^scale draws"},
     {"a", 0, 100, 57, "percent of the upper left quadrant"},
     {"b", 0, 100, 19, "percent of the upper right quadrant"},
     {"c", 0, 100, 19, "percent of the lower left quadrant"},
     permute_parameter}};

constexpr std::array<GeneratorInfo, 10> generator_table{{
    {"empty", "n vertices, no edge", empty_params},
    {"path", "the path 0 - 1 - ... - n-1", path_params},
    {"cycle", "the ring of n vertices", cycle_params},
    {"star", "centre 0 with an edge to each other vertex", star_params},
    {"complete", "an edge between each two vertices", complete_params},
    {"grid", "rows x cols grid, 4 neighbours", grid_params},
    {"cliques", "disjoint cliques, then isolated vertices", cliques_params},
    {"gnm", "uniform simple undirected graph with m edges", gnm_params},
    {"gnm-directed", "uniform simple digraph with m arcs", gnm_directed_params},
    {"rmat", "R-MAT graph, made undirected", rmat_params},
}};

// Read access to the resolved parameters of a spec.
class Params {
 public:
  explicit Params(const GeneratorSpec& spec) : spec_(&spec) {}

  [[nodiscard]] std::int64_t get(std::string_view key) const {
    for (const auto& [name, value] : spec_->params) {
      if (name == key) {
        return value;
      }
    }
    throw std::logic_error("generator parameter is missing");
  }

  [[nodiscard]] index_t vertices(std::string_view key) const {
    return static_cast<index_t>(get(key));
  }

 private:
  const GeneratorSpec* spec_;
};

void add_edge(EntryList& list, index_t u, index_t v) {
  list.rows.push_back(u);
  list.cols.push_back(v);
  list.rows.push_back(v);
  list.cols.push_back(u);
}

EntryList with_vertices(index_t n) {
  EntryList list;
  list.vertices = n;
  return list;
}

EntryList build_empty(const Params& p, Rng& /*rng*/) { return with_vertices(p.vertices("n")); }

EntryList build_path(const Params& p, Rng& /*rng*/) {
  EntryList list = with_vertices(p.vertices("n"));
  for (index_t i = 0; i + 1 < list.vertices; ++i) {
    add_edge(list, i, i + 1);
  }
  return list;
}

EntryList build_cycle(const Params& p, Rng& /*rng*/) {
  EntryList list = with_vertices(p.vertices("n"));
  for (index_t i = 0; i < list.vertices; ++i) {
    add_edge(list, i, (i + 1) % list.vertices);
  }
  return list;
}

EntryList build_star(const Params& p, Rng& /*rng*/) {
  EntryList list = with_vertices(p.vertices("n"));
  for (index_t i = 1; i < list.vertices; ++i) {
    add_edge(list, 0, i);
  }
  return list;
}

void add_clique(EntryList& list, index_t first, index_t size) {
  for (index_t i = first; i < first + size; ++i) {
    for (index_t j = i + 1; j < first + size; ++j) {
      add_edge(list, i, j);
    }
  }
}

EntryList build_complete(const Params& p, Rng& /*rng*/) {
  EntryList list = with_vertices(p.vertices("n"));
  add_clique(list, 0, list.vertices);
  return list;
}

EntryList build_grid(const Params& p, Rng& /*rng*/) {
  const index_t rows = p.vertices("rows");
  const index_t cols = p.vertices("cols");
  EntryList list = with_vertices(rows * cols);
  for (index_t r = 0; r < rows; ++r) {
    for (index_t c = 0; c < cols; ++c) {
      const index_t v = r * cols + c;
      if (c + 1 < cols) {
        add_edge(list, v, v + 1);
      }
      if (r + 1 < rows) {
        add_edge(list, v, v + cols);
      }
    }
  }
  return list;
}

EntryList build_cliques(const Params& p, Rng& /*rng*/) {
  const index_t count = p.vertices("count");
  const index_t size = p.vertices("size");
  EntryList list = with_vertices(count * size + p.vertices("isolated"));
  for (index_t k = 0; k < count; ++k) {
    add_clique(list, k * size, size);
  }
  return list;
}

// Floyd's sampling of m distinct numbers in [0, total), sorted.
std::vector<std::uint64_t> sample(std::uint64_t total, std::uint64_t m, Rng& rng) {
  std::unordered_set<std::uint64_t> chosen;  // a membership test only
  std::vector<std::uint64_t> result;
  result.reserve(static_cast<std::size_t>(m));
  chosen.reserve(static_cast<std::size_t>(m));
  for (std::uint64_t j = total - m; j < total; ++j) {
    const std::uint64_t t = rng.below(j + 1);
    const std::uint64_t pick = chosen.contains(t) ? j : t;
    chosen.insert(pick);
    result.push_back(pick);
  }
  std::sort(result.begin(), result.end());
  return result;
}

EntryList build_gnm(const Params& p, Rng& rng) {
  const auto n = static_cast<std::uint64_t>(p.get("n"));
  EntryList list = with_vertices(static_cast<index_t>(n));
  const auto start = [n](std::uint64_t u) { return u * (2 * n - u - 1) / 2; };
  for (const std::uint64_t x :
       sample(n * (n - 1) / 2, static_cast<std::uint64_t>(p.get("m")), rng)) {
    // The largest u with start(u) <= x.
    std::uint64_t low = 0;
    std::uint64_t high = n - 1;
    while (high - low > 1) {
      const std::uint64_t middle = low + (high - low) / 2;
      if (start(middle) <= x) {
        low = middle;
      } else {
        high = middle;
      }
    }
    const std::uint64_t v = low + 1 + x - start(low);
    add_edge(list, static_cast<index_t>(low), static_cast<index_t>(v));
  }
  return list;
}

EntryList build_gnm_directed(const Params& p, Rng& rng) {
  const auto n = static_cast<std::uint64_t>(p.get("n"));
  EntryList list = with_vertices(static_cast<index_t>(n));
  for (const std::uint64_t x : sample(n * (n - 1), static_cast<std::uint64_t>(p.get("m")), rng)) {
    const std::uint64_t u = x / (n - 1);
    const std::uint64_t r = x % (n - 1);
    const std::uint64_t v = r < u ? r : r + 1;
    list.rows.push_back(static_cast<index_t>(u));
    list.cols.push_back(static_cast<index_t>(v));
  }
  return list;
}

EntryList build_rmat(const Params& p, Rng& rng) {
  const auto scale = static_cast<unsigned>(p.get("scale"));
  const auto a = static_cast<std::uint64_t>(p.get("a"));
  const std::uint64_t ab = a + static_cast<std::uint64_t>(p.get("b"));
  const std::uint64_t abc = ab + static_cast<std::uint64_t>(p.get("c"));
  EntryList list = with_vertices(static_cast<index_t>(std::int64_t{1} << scale));
  const std::uint64_t draws = static_cast<std::uint64_t>(p.get("edge_factor")) << scale;
  list.rows.reserve(static_cast<std::size_t>(2 * draws));
  list.cols.reserve(static_cast<std::size_t>(2 * draws));
  for (std::uint64_t e = 0; e < draws; ++e) {
    std::uint32_t u = 0;
    std::uint32_t v = 0;
    for (unsigned level = 0; level < scale; ++level) {
      const std::uint64_t t = rng.below(100);
      const std::uint32_t bit = std::uint32_t{1} << (scale - 1 - level);
      if (t < a) {
        continue;
      }
      if (t < ab) {
        v |= bit;
      } else if (t < abc) {
        u |= bit;
      } else {
        u |= bit;
        v |= bit;
      }
    }
    add_edge(list, static_cast<index_t>(u), static_cast<index_t>(v));
  }
  return list;
}

// The checks that need more than one parameter. No value: the spec is valid.
using Check = std::optional<std::string> (*)(const Params&);

std::optional<std::string> no_check(const Params& /*p*/) { return std::nullopt; }

std::optional<std::string> check_grid(const Params& p) {
  const std::int64_t product = p.get("rows") * p.get("cols");
  if (product > max_vertices) {
    return "generator 'grid' needs rows * cols <= 16777216; found " + text::format_int(product);
  }
  return std::nullopt;
}

std::optional<std::string> check_cliques(const Params& p) {
  const std::int64_t count = p.get("count");
  const std::int64_t size = p.get("size");
  const std::int64_t vertices = count * size + p.get("isolated");
  if (vertices > max_vertices) {
    return "generator 'cliques' needs count * size + isolated <= 16777216; found " +
           text::format_int(vertices);
  }
  const std::int64_t entries = count * size * (size - 1);
  if (entries > max_stored) {
    return "generator 'cliques' needs count * size * (size - 1) <= 268435456; found " +
           text::format_int(entries);
  }
  return std::nullopt;
}

std::optional<std::string> check_edge_count(const Params& p, std::int64_t pairs, std::int64_t limit,
                                            std::string_view name) {
  const std::int64_t most = std::min(pairs, limit);
  const std::int64_t m = p.get("m");
  if (m > most) {
    return "parameter 'm' of generator '" + std::string(name) + "' is " + text::format_int(m) +
           "; the range is 0.." + text::format_int(most) +
           " for n = " + text::format_int(p.get("n"));
  }
  return std::nullopt;
}

std::optional<std::string> check_gnm(const Params& p) {
  const std::int64_t n = p.get("n");
  return check_edge_count(p, n * (n - 1) / 2, std::int64_t{1} << 26, "gnm");
}

std::optional<std::string> check_gnm_directed(const Params& p) {
  const std::int64_t n = p.get("n");
  return check_edge_count(p, n * (n - 1), std::int64_t{1} << 27, "gnm-directed");
}

std::optional<std::string> check_rmat(const Params& p) {
  const std::int64_t sum = p.get("a") + p.get("b") + p.get("c");
  if (sum > 100) {
    return "generator 'rmat' needs a + b + c <= 100; found " + text::format_int(sum);
  }
  return std::nullopt;
}

using Build = EntryList (*)(const Params&, Rng&);

struct Strategy {
  Build build;
  Check check;
};

// The build functions, in the order of generator_table (strategy pattern).
constexpr std::array<Strategy, generator_table.size()> strategies{{
    {build_empty, no_check},
    {build_path, no_check},
    {build_cycle, no_check},
    {build_star, no_check},
    {build_complete, no_check},
    {build_grid, check_grid},
    {build_cliques, check_cliques},
    {build_gnm, check_gnm},
    {build_gnm_directed, check_gnm_directed},
    {build_rmat, check_rmat},
}};

std::optional<std::size_t> find_generator(std::string_view name) {
  for (std::size_t k = 0; k < generator_table.size(); ++k) {
    if (generator_table[k].name == name) {
      return k;
    }
  }
  return std::nullopt;
}

std::string known_names() {
  std::string result;
  for (const GeneratorInfo& info : generator_table) {
    result += result.empty() ? "" : ", ";
    result += info.name;
  }
  return result;
}

std::string known_keys(const GeneratorInfo& info) {
  std::string result;
  for (const GeneratorParameter& parameter : info.parameters) {
    result += result.empty() ? "" : ", ";
    result += parameter.name;
  }
  return result;
}

std::string range_text(const GeneratorParameter& parameter) {
  return text::format_int(parameter.min) + ".." + text::format_int(parameter.max);
}

// Checks a resolved spec. No value: the spec is valid.
std::optional<std::string> spec_error(const GeneratorSpec& spec) {
  const auto index = find_generator(spec.name);
  if (!index.has_value()) {
    return "unknown generator '" + spec.name + "'; known generators: " + known_names();
  }
  const GeneratorInfo& info = generator_table[*index];
  if (spec.params.size() != info.parameters.size()) {
    return "generator '" + spec.name + "' needs the parameters " + known_keys(info);
  }
  for (std::size_t k = 0; k < spec.params.size(); ++k) {
    const GeneratorParameter& parameter = info.parameters[k];
    const auto& [key, value] = spec.params[k];
    if (key != parameter.name) {
      return "generator '" + spec.name + "' needs the parameters " + known_keys(info);
    }
    if (value < parameter.min || value > parameter.max) {
      return "parameter '" + key + "' of generator '" + spec.name + "' is " +
             text::format_int(value) + "; the range is " + range_text(parameter);
    }
  }
  return strategies[*index].check(Params(spec));
}

[[noreturn]] void usage(const std::string& message) { throw UsageError(message); }

// Parses "key=value" into the slot of the key.
void parse_parameter(std::string_view item, std::string_view text, const GeneratorInfo& info,
                     std::vector<std::optional<std::int64_t>>& values) {
  const std::string name(info.name);
  if (item.empty()) {
    usage("generator spec '" + std::string(text) + "' has an empty parameter");
  }
  const std::size_t equal = item.find('=');
  if (equal == std::string_view::npos) {
    usage("parameter '" + std::string(item) + "' of generator '" + name +
          "' needs the form key=value");
  }
  const std::string_view key = item.substr(0, equal);
  const std::string_view value = item.substr(equal + 1);
  std::size_t slot = info.parameters.size();
  for (std::size_t k = 0; k < info.parameters.size(); ++k) {
    if (info.parameters[k].name == key) {
      slot = k;
    }
  }
  if (slot == info.parameters.size()) {
    usage("generator '" + name + "' has no parameter '" + std::string(key) +
          "' (parameters: " + known_keys(info) + ")");
  }
  if (values[slot].has_value()) {
    usage("parameter '" + std::string(key) + "' is given two times");
  }
  const auto parsed = text::parse_int64(value);
  if (!parsed.ok()) {
    usage("parameter '" + std::string(key) + "' of generator '" + name + "': value '" +
          std::string(value) + "' is not an integer");
  }
  values[slot] = parsed.value;
}

}  // namespace

std::span<const GeneratorInfo> generator_list() noexcept { return generator_table; }

GeneratorSpec parse_generator_spec(std::string_view text) {
  if (text.empty()) {
    usage("the generator spec is empty; known generators: " + known_names());
  }
  const std::size_t colon = text.find(':');
  const std::string_view name = text.substr(0, colon);
  const auto index = find_generator(name);
  if (!index.has_value()) {
    usage("unknown generator '" + std::string(name) + "'; known generators: " + known_names());
  }
  const GeneratorInfo& info = generator_table[*index];
  std::vector<std::optional<std::int64_t>> values(info.parameters.size());
  if (colon != std::string_view::npos) {
    std::string_view rest = text.substr(colon + 1);
    if (rest.empty()) {
      usage("generator spec '" + std::string(text) + "' has no parameter after ':'");
    }
    while (true) {
      const std::size_t comma = rest.find(',');
      parse_parameter(rest.substr(0, comma), text, info, values);
      if (comma == std::string_view::npos) {
        break;
      }
      rest = rest.substr(comma + 1);
    }
  }
  GeneratorSpec spec;
  spec.name = std::string(name);
  for (std::size_t k = 0; k < values.size(); ++k) {
    const GeneratorParameter& parameter = info.parameters[k];
    const auto value = values[k].has_value() ? values[k] : parameter.default_value;
    if (!value.has_value()) {
      usage("generator '" + spec.name + "' needs the parameter '" + std::string(parameter.name) +
            "' (range " + range_text(parameter) + ")");
    }
    spec.params.emplace_back(std::string(parameter.name), *value);
  }
  const auto error = spec_error(spec);
  if (error.has_value()) {
    usage(*error);
  }
  return spec;
}

std::string canonical_params(const GeneratorSpec& spec) {
  std::string result;
  for (const auto& [key, value] : spec.params) {
    result += result.empty() ? "" : ",";
    result += key + "=" + text::format_int(value);
  }
  return result;
}

std::string format_generator_spec(const GeneratorSpec& spec) {
  return spec.name + ":" + canonical_params(spec);
}

NormalizeResult generate(const GeneratorSpec& spec, std::uint64_t seed) {
  const auto error = spec_error(spec);
  if (error.has_value()) {
    throw std::invalid_argument(*error);
  }
  const std::size_t index = find_generator(spec.name).value_or(0);
  const Params params(spec);
  Rng rng(derive_seed(seed, std::string(stream::generator_prefix) + spec.name));
  NormalizeResult result = normalize(strategies[index].build(params, rng));
  if (params.get("permute") == 0) {
    return result;
  }
  const auto& s = result.form.structure;
  Rng permute_rng(derive_seed(seed, stream::permute));
  const std::vector<index_t> order = random_permutation(s.rows(), permute_rng);
  EntryList list = with_vertices(s.rows());
  list.rows.reserve(static_cast<std::size_t>(s.entries()));
  list.cols.reserve(static_cast<std::size_t>(s.entries()));
  for (index_t i = 0; i < s.rows(); ++i) {
    const auto row = static_cast<std::size_t>(i);
    for (auto k = static_cast<std::size_t>(s.row_ptr()[row]);
         k < static_cast<std::size_t>(s.row_ptr()[row + 1]); ++k) {
      list.rows.push_back(order[row]);
      list.cols.push_back(order[static_cast<std::size_t>(s.col_idx()[k])]);
    }
  }
  const Corrections corrections = result.corrections;
  result = normalize(std::move(list));
  result.corrections = corrections;
  return result;
}

}  // namespace sagmal
