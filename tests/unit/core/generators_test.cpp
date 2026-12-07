// Tests of the generators of tiny graphs and of the generator spec
// (docs/architecture.md, 12.7).

#include "sagmal/core/internal/generators.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/errors.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"
#include "support/csr_compare.hpp"
#include "support/graph_properties.hpp"
#include "support/seeds.hpp"

namespace sagmal {
namespace {

NormalizeResult make(const std::string& text, std::uint64_t seed = 42) {
  return generate(parse_generator_spec(text), seed);
}

std::uint64_t hash_of(const NormalizeResult& result) {
  return graph_hash(result.form.structure, result.form.values);
}

struct KnownAnswer {
  std::string spec;
  index_t vertices = 0;
  offset_t entries = 0;
  std::optional<bool> symmetric;
  std::optional<index_t> components;
  std::optional<std::int64_t> triangles;
  std::optional<offset_t> max_degree;
};

class GeneratorsKnownAnswers : public ::testing::TestWithParam<KnownAnswer> {};

TEST_P(GeneratorsKnownAnswers, MatchSection6) {
  const KnownAnswer& c = GetParam();
  const NormalizeResult result = make(c.spec);
  const CsrMatrix<pattern_t>& s = result.form.structure;
  EXPECT_EQ(s.rows(), c.vertices);
  EXPECT_EQ(s.entries(), c.entries);
  if (c.symmetric.has_value()) {
    EXPECT_EQ(is_symmetric(s, result.form.values), *c.symmetric);
  }
  if (c.components.has_value()) {
    EXPECT_EQ(testing::count_components(s), *c.components);
  }
  if (c.triangles.has_value()) {
    EXPECT_EQ(testing::count_triangles(s), *c.triangles);
  }
  if (c.max_degree.has_value()) {
    EXPECT_EQ(testing::max_degree(s), *c.max_degree);
  }
}

std::vector<KnownAnswer> known_answers() {
  return {
      {"empty:n=0", 0, 0, true, 0, 0, 0},
      {"empty:n=5", 5, 0, true, 5, 0, 0},
      {"path:n=1", 1, 0, true, 1, 0, 0},
      {"path:n=2", 2, 2, true, 1, 0, 1},
      {"path:n=10", 10, 18, true, 1, 0, 2},
      {"cycle:n=3", 3, 6, true, 1, 1, 2},
      {"cycle:n=8", 8, 16, true, 1, 0, 2},
      {"star:n=1", 1, 0, true, 1, 0, 0},
      {"star:n=7", 7, 12, true, 1, 0, 6},
      {"complete:n=1", 1, 0, true, 1, 0, 0},
      {"complete:n=6", 6, 30, true, 1, 20, 5},
      {"grid:rows=1,cols=1", 1, 0, true, 1, 0, 0},
      {"grid:rows=3,cols=4", 12, 34, true, 1, 0, 4},
      {"grid:rows=1,cols=5", 5, 8, true, 1, 0, 2},
      {"cliques:count=3,size=4,isolated=2", 14, 36, true, 5, 12, 3},
      {"cliques:count=2,size=1", 2, 0, true, 2, 0, 0},
      {"gnm:n=5,m=10", 5, 20, true, 1, 10, 4},
      {"gnm:n=20,m=30", 20, 60, true, std::nullopt, std::nullopt, std::nullopt},
      {"gnm:n=1,m=0", 1, 0, true, 1, 0, 0},
      {"gnm-directed:n=4,m=12", 4, 12, true, 1, std::nullopt, 3},
      {"gnm-directed:n=10,m=30", 10, 30, std::nullopt, std::nullopt, std::nullopt, std::nullopt},
      {"gnm-directed:n=3,m=0", 3, 0, true, 3, 0, 0},
  };
}

std::string test_name_of(const std::string& spec) {
  std::string name;
  for (const char c : spec) {
    const bool keep = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    name.push_back(keep ? c : '_');
  }
  return name;
}

INSTANTIATE_TEST_SUITE_P(Generators, GeneratorsKnownAnswers, ::testing::ValuesIn(known_answers()),
                         [](const auto& test_case) { return test_name_of(test_case.param.spec); });

TEST(Generators, RmatKnownAnswers) {
  for (const std::string spec : {"rmat:scale=4", "rmat:scale=6,edge_factor=4,a=25,b=25,c=25"}) {
    SCOPED_TRACE(spec);
    const NormalizeResult result = make(spec);
    const auto& s = result.form.structure;
    const GeneratorSpec parsed = parse_generator_spec(spec);
    const auto scale = parsed.params[0].second;
    const auto edge_factor = parsed.params[1].second;
    EXPECT_EQ(s.rows(), index_t{1} << scale);
    EXPECT_LE(s.entries(), 2 * edge_factor << scale);
    EXPECT_GT(s.entries(), 0);
    EXPECT_TRUE(is_symmetric(s, result.form.values));
  }
}

std::vector<std::string> one_spec_each() {
  return {"empty:n=4",
          "path:n=6",
          "cycle:n=5",
          "star:n=5",
          "complete:n=5",
          "grid:rows=3,cols=3",
          "cliques:count=2,size=3,isolated=1",
          "gnm:n=12,m=20",
          "gnm-directed:n=12,m=30",
          "rmat:scale=5,edge_factor=4"};
}

TEST(Generators, ResultIsNormalForm) {
  for (const std::string& spec : one_spec_each()) {
    for (const std::string& variant : {spec, spec + ",permute=1"}) {
      SCOPED_TRACE(variant);
      const NormalizeResult result = make(variant);
      const auto& s = result.form.structure;
      EXPECT_EQ(s.rows(), s.cols());
      EXPECT_TRUE(result.form.values.empty());
      EXPECT_FALSE(find_csr_defect(s.rows(), s.cols(), s.row_ptr(), s.col_idx(), 0).has_value());
      for (index_t i = 0; i < s.rows(); ++i) {
        EXPECT_FALSE(testing::has_entry(s, i, i)) << "self-loop at " << i;
      }
      // A second normalize changes nothing.
      EntryList list;
      list.vertices = s.rows();
      for (index_t i = 0; i < s.rows(); ++i) {
        for (offset_t k = s.row_ptr()[static_cast<std::size_t>(i)];
             k < s.row_ptr()[static_cast<std::size_t>(i) + 1]; ++k) {
          list.rows.push_back(i);
          list.cols.push_back(s.col_idx()[static_cast<std::size_t>(k)]);
        }
      }
      const NormalizeResult again = normalize(std::move(list));
      EXPECT_TRUE(testing::same_form(again.form, result.form));
      EXPECT_EQ(again.corrections, Corrections{});
    }
  }
}

TEST(Generators, GoldenHashes) {
  // The values of the first build (GCC 15). GCC 10 and Clang 14 give the
  // same values.
  const std::vector<std::pair<std::string, std::string>> golden{
      {"path:n=2", "b7c3dba2f92c1c1c"},  // the model value of 12.6
      {"empty:n=4", "809bbe41523dc355"},
      {"path:n=6", "c30502d24ba21a11"},
      {"cycle:n=5", "93e0f075a08e896a"},
      {"star:n=5", "5bbb40801f014550"},
      {"complete:n=5", "da73e3dab1fcea35"},
      {"grid:rows=3,cols=3", "e67a8c84edf88006"},
      {"cliques:count=2,size=3,isolated=1", "dfbc705390ed381f"},
      {"gnm:n=12,m=20", "4527bec759707b74"},
      {"gnm-directed:n=12,m=30", "66a3becd3e68bad8"},
      {"rmat:scale=5,edge_factor=4", "4707f29c0cf5df12"},
      {"path:n=6,permute=1", "106a0342e9a45edf"},
  };
  for (const auto& [spec, hash] : golden) {
    EXPECT_EQ(text::format_hex16(hash_of(make(spec, 42))), hash) << spec;
  }
}

TEST(Generators, SameSeedSameGraph) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    for (const std::string spec : {"gnm:n=30,m=50", "gnm-directed:n=30,m=50",
                                   "rmat:scale=5,edge_factor=4", "path:n=9,permute=1"}) {
      const NormalizeResult first = make(spec, seed);
      const NormalizeResult second = make(spec, seed);
      EXPECT_TRUE(testing::same_form(first.form, second.form)) << spec;
      EXPECT_EQ(first.corrections, second.corrections) << spec;
    }
  }
}

TEST(Generators, SeedChangesRandomOnes) {
  for (const std::string spec : {"gnm:n=30,m=40", "gnm-directed:n=30,m=40", "rmat:scale=5"}) {
    EXPECT_NE(hash_of(make(spec, 1)), hash_of(make(spec, 2))) << spec;
  }
}

TEST(Generators, DeterministicIgnoreSeedWithoutPermute) {
  for (const std::string spec : {"empty:n=3", "path:n=7", "cycle:n=6", "star:n=4", "complete:n=4",
                                 "grid:rows=2,cols=3", "cliques:count=2,size=3"}) {
    const std::uint64_t first = hash_of(make(spec, testing::test_seeds[0]));
    for (const std::uint64_t seed : testing::test_seeds) {
      EXPECT_EQ(hash_of(make(spec, seed)), first) << spec << " seed=" << seed;
    }
  }
}

std::vector<offset_t> sorted_degrees(const CsrMatrix<pattern_t>& graph) {
  std::vector<offset_t> result = testing::degrees(graph);
  std::sort(result.begin(), result.end());
  return result;
}

TEST(Generators, PermuteKeepsDegreesAndComponents) {
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    for (const std::string spec :
         {"cliques:count=3,size=4,isolated=3", "gnm:n=24,m=30", "star:n=9", "grid:rows=3,cols=5"}) {
      const NormalizeResult plain = make(spec, seed);
      const NormalizeResult permuted = make(spec + ",permute=1", seed);
      const auto& a = plain.form.structure;
      const auto& b = permuted.form.structure;
      EXPECT_EQ(a.rows(), b.rows()) << spec;
      EXPECT_EQ(a.entries(), b.entries()) << spec;
      EXPECT_EQ(sorted_degrees(a), sorted_degrees(b)) << spec;
      EXPECT_EQ(testing::count_components(a), testing::count_components(b)) << spec;
      EXPECT_EQ(testing::count_triangles(a), testing::count_triangles(b)) << spec;
      EXPECT_TRUE(is_symmetric(b, permuted.form.values)) << spec;
    }
  }
}

TEST(Generators, PermuteChangesNumbering) {
  for (const std::uint64_t seed : testing::test_seeds) {
    EXPECT_NE(hash_of(make("path:n=20,permute=1", seed)), hash_of(make("path:n=20", seed)))
        << "seed=" << seed;
  }
}

TEST(Generators, GnmDirectedNotSymmetric) {
  const NormalizeResult result = make("gnm-directed:n=10,m=20", 42);
  EXPECT_FALSE(is_symmetric(result.form.structure, result.form.values));
}

TEST(Generators, RmatHasCorrections) {
  const NormalizeResult result = make("rmat:scale=6", 42);
  EXPECT_GT(result.corrections.self_loops, 0);
  EXPECT_GT(result.corrections.merged, 0);
  EXPECT_EQ(result.corrections.added, 0);
}

TEST(Generators, GenerateRefusesInvalidSpec) {
  EXPECT_THROW(static_cast<void>(generate(GeneratorSpec{"nope", {}}, 1)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(generate(GeneratorSpec{"path", {{"n", 0}, {"permute", 0}}}, 1)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(generate(GeneratorSpec{"path", {{"permute", 0}, {"n", 3}}}, 1)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(generate(GeneratorSpec{"path", {{"n", 3}}}, 1)),
               std::invalid_argument);
}

TEST(GeneratorSpec, ParsesAndFillsDefaults) {
  const GeneratorSpec rmat = parse_generator_spec("rmat:scale=3");
  EXPECT_EQ(rmat.name, "rmat");
  const std::vector<std::pair<std::string, std::int64_t>> expected{
      {"scale", 3}, {"edge_factor", 16}, {"a", 57}, {"b", 19}, {"c", 19}, {"permute", 0}};
  EXPECT_EQ(rmat.params, expected);
  const GeneratorSpec cliques = parse_generator_spec("cliques:size=+3,count=02,permute=1");
  const std::vector<std::pair<std::string, std::int64_t>> cliques_expected{
      {"count", 2}, {"size", 3}, {"isolated", 0}, {"permute", 1}};
  EXPECT_EQ(cliques.params, cliques_expected);
  EXPECT_EQ(canonical_params(cliques), "count=2,size=3,isolated=0,permute=1");
}

TEST(GeneratorSpec, CanonicalOrder) {
  EXPECT_EQ(format_generator_spec(parse_generator_spec("gnm:m=2,n=5")), "gnm:n=5,m=2,permute=0");
  EXPECT_EQ(canonical_params(parse_generator_spec("grid:cols=5,rows=4")),
            "rows=4,cols=5,permute=0");
}

TEST(GeneratorSpec, PropertyRoundTrip) {
  const auto list = generator_list();
  for (const std::uint64_t seed : testing::test_seeds) {
    SCOPED_TRACE("seed=" + std::to_string(seed));
    Rng rng(seed);
    for (int round = 0; round < 50; ++round) {
      const GeneratorInfo& info = list[static_cast<std::size_t>(rng.below(list.size()))];
      // The parameters in a random order, each one given or left out.
      std::vector<std::string> items;
      for (const GeneratorParameter& parameter : info.parameters) {
        if (parameter.default_value.has_value() && rng.below(2) == 0) {
          continue;
        }
        const auto span =
            static_cast<std::uint64_t>(std::min<std::int64_t>(parameter.max - parameter.min, 5));
        const std::int64_t value = parameter.min + static_cast<std::int64_t>(rng.below(span + 1));
        items.push_back(std::string(parameter.name) + "=" + text::format_int(value));
      }
      for (std::size_t k = items.size(); k > 1; --k) {
        std::swap(items[k - 1], items[static_cast<std::size_t>(rng.below(k))]);
      }
      std::string spec_text(info.name);
      for (std::size_t k = 0; k < items.size(); ++k) {
        spec_text += (k == 0 ? ":" : ",") + items[k];
      }
      try {
        const GeneratorSpec spec = parse_generator_spec(spec_text);
        EXPECT_EQ(parse_generator_spec(format_generator_spec(spec)), spec) << spec_text;
        EXPECT_EQ(spec.params.size(), info.parameters.size());
      } catch (const UsageError& error) {
        // A random spec can break a rule of more than one parameter.
        EXPECT_NE(std::string(error.what()).find("generator '"), std::string::npos) << error.what();
      }
    }
  }
}

struct RejectCase {
  std::string name;
  std::string spec;
  std::string reason;  // a part of the message
};

class GeneratorSpecRejects : public ::testing::TestWithParam<RejectCase> {};

TEST_P(GeneratorSpecRejects, GivesUsageError) {
  const RejectCase& c = GetParam();
  try {
    static_cast<void>(parse_generator_spec(c.spec));
    FAIL() << "no error for " << c.spec;
  } catch (const UsageError& error) {
    EXPECT_NE(std::string(error.what()).find(c.reason), std::string::npos) << error.what();
  }
}

const std::string all_names =
    "empty, path, cycle, star, complete, grid, cliques, gnm, gnm-directed, rmat";

std::vector<RejectCase> reject_cases() {
  return {
      {"empty", "", "the generator spec is empty; known generators: " + all_names},
      {"unknown_name", "tree:n=3", "unknown generator 'tree'; known generators: " + all_names},
      {"colon_only", "gnm:", "generator spec 'gnm:' has no parameter after ':'"},
      {"missing_equal", "gnm:n", "parameter 'n' of generator 'gnm' needs the form key=value"},
      {"trailing_comma", "gnm:n=5,m=2,", "generator spec 'gnm:n=5,m=2,' has an empty parameter"},
      {"unknown_key", "gnm:n=5,k=2",
       "generator 'gnm' has no parameter 'k' (parameters: n, m, permute)"},
      {"key_two_times", "gnm:n=5,n=6,m=1", "parameter 'n' is given two times"},
      {"missing_required", "gnm:n=5",
       "generator 'gnm' needs the parameter 'm' (range 0..67108864)"},
      {"no_parameters", "path", "generator 'path' needs the parameter 'n' (range 1..16777216)"},
      {"not_integer", "path:n=1.5",
       "parameter 'n' of generator 'path': value '1.5' is not an integer"},
      {"empty_value", "path:n=", "value '' is not an integer"},
      {"out_of_range", "path:n=0",
       "parameter 'n' of generator 'path' is 0; the range is 1..16777216"},
      {"permute_2", "path:n=3,permute=2",
       "parameter 'permute' of generator 'path' is 2; the range is 0..1"},
      {"gnm_too_many_edges", "gnm:n=10,m=46",
       "parameter 'm' of generator 'gnm' is 46; the range is 0..45 for n = 10"},
      {"gnm_directed_too_many_arcs", "gnm-directed:n=10,m=91",
       "parameter 'm' of generator 'gnm-directed' is 91; the range is 0..90 for n = 10"},
      {"complete_too_large", "complete:n=4097",
       "parameter 'n' of generator 'complete' is 4097; the range is 1..4096"},
      {"grid_product", "grid:rows=4096,cols=4097",
       "generator 'grid' needs rows * cols <= 16777216; found 16781312"},
      {"cliques_vertices", "cliques:count=16777216,size=2",
       "generator 'cliques' needs count * size + isolated <= 16777216; found 33554432"},
      {"cliques_entries", "cliques:count=20,size=4096",
       "generator 'cliques' needs count * size * (size - 1) <= 268435456; found 335462400"},
      {"rmat_sum", "rmat:scale=3,a=60,b=30,c=20",
       "generator 'rmat' needs a + b + c <= 100; found 110"},
  };
}

INSTANTIATE_TEST_SUITE_P(GeneratorSpec, GeneratorSpecRejects, ::testing::ValuesIn(reject_cases()),
                         [](const auto& test_case) { return test_case.param.name; });

TEST(GeneratorList, NamesUniqueAndPermuteLast) {
  std::set<std::string> names;
  for (const GeneratorInfo& info : generator_list()) {
    EXPECT_TRUE(names.insert(std::string(info.name)).second) << info.name;
    ASSERT_FALSE(info.parameters.empty());
    EXPECT_EQ(info.parameters.back().name, "permute");
    EXPECT_EQ(info.parameters.back().default_value, std::optional<std::int64_t>{0});
    std::set<std::string> keys;
    for (const GeneratorParameter& parameter : info.parameters) {
      EXPECT_TRUE(keys.insert(std::string(parameter.name)).second) << parameter.name;
      EXPECT_LE(parameter.min, parameter.max);
      EXPECT_FALSE(parameter.description.empty());
    }
  }
  EXPECT_EQ(names.size(), 10U);
}

}  // namespace
}  // namespace sagmal
