// The graph reader: the base form, the hash, the direction, the weights and
// the [WARN] lines (docs/architecture.md, 12.6 and 12.8).

#include "sagmal/core/internal/graph_reader.hpp"

#include <cstdint>
#include <filesystem>
#include <istream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csrbin.hpp"
#include "sagmal/core/internal/generators.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/matrix_market.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/internal/weights.hpp"

namespace sagmal {

namespace {

// The base form of a source, before the direction and the weights.
struct BaseForm {
  NormalForm form;
  Corrections corrections;
  bool symmetric = false;
  std::uint64_t hash = 0;
};

BaseForm read_file(const InputOpener& opener, const std::filesystem::path& file,
                   const std::string& name, ValueCheck check) {
  const GraphFormat format = graph_format_of(file);
  const std::unique_ptr<std::istream> in = opener.open(file);
  BaseForm base;
  if (format == GraphFormat::csrbin) {
    CsrbinContent content = read_csrbin(*in, name, check);
    base.form = std::move(content.form);
    base.symmetric = content.symmetric;
    base.hash = content.hash;
  } else {
    NormalizeResult result = normalize(read_matrix_market(*in, name, check));
    base.form = std::move(result.form);
    base.corrections = result.corrections;
    base.symmetric = is_symmetric(base.form.structure, base.form.values);
    base.hash = graph_hash(base.form.structure, base.form.values);
  }
  return base;
}

BaseForm read_generator(const GeneratorSpec& spec, std::uint64_t seed) {
  NormalizeResult result = generate(spec, seed);
  BaseForm base;
  base.form = std::move(result.form);
  base.corrections = result.corrections;
  base.symmetric = is_symmetric(base.form.structure, base.form.values);
  base.hash = graph_hash(base.form.structure, base.form.values);
  return base;
}

}  // namespace

void warn_corrections(Log& log, const std::string& name, const Corrections& corrections,
                      bool had_values, bool generator) {
  const std::string head = "graph '" + name + "': ";
  if (!generator && corrections.self_loops > 0) {
    log.warn(head + text::format_int(corrections.self_loops) + " self-loops removed");
  }
  if (!generator && corrections.merged > 0) {
    log.warn(head + text::format_int(corrections.merged) + " multiple arcs merged" +
             (had_values ? "; each keeps the largest weight" : ""));
  }
  if (corrections.added > 0) {
    log.warn(head + "graph made symmetric; " + text::format_int(corrections.added) + " arcs added");
  }
  if (corrections.unequal > 0) {
    log.warn(head + text::format_int(corrections.unequal) +
             " edges had different weights in the two directions; both arcs got the larger "
             "weight");
  }
}

StandardGraphReader::StandardGraphReader(const InputOpener& opener, Log& log)
    : opener_(&opener), log_(&log) {}

LoadedGraph StandardGraphReader::read(const GraphRequest& request) const {
  const ValueCheck check =
      request.weights == Weights::file_or_seed ? ValueCheck::weight : ValueCheck::finite;
  LoadedGraph loaded;
  BaseForm base;
  if (request.source.kind == SourceKind::generator) {
    const GeneratorSpec& spec = request.source.generator;
    loaded.identity.name = spec.name;
    loaded.identity.source = SourceKind::generator;
    loaded.identity.params = canonical_params(spec);
    base = read_generator(spec, request.seed);
  } else {
    const std::filesystem::path& file = request.source.file;
    loaded.identity.name = display_name(file);
    loaded.identity.source = SourceKind::file;
    base = read_file(*opener_, file, loaded.identity.name, check);
  }
  loaded.identity.hash = base.hash;
  loaded.corrections = base.corrections;

  NormalForm form = std::move(base.form);
  // A request without weights drops the values before the symmetry step.
  // Thus a pattern never gets a [WARN] line about weights. A symmetric
  // matrix with values has a symmetric pattern, so only a matrix that is not
  // symmetric needs a new check.
  bool symmetric = base.symmetric;
  if (request.weights == Weights::none && !form.values.empty()) {
    form.values.clear();
    symmetric = symmetric || is_symmetric(form.structure, form.values);
  }
  const bool keeps_values = !form.values.empty();
  if (request.direction == Direction::undirected && !symmetric) {
    NormalizeResult result = make_undirected(form);
    form = std::move(result.form);
    symmetric = true;
    loaded.corrections.added += result.corrections.added;
    loaded.corrections.unequal += result.corrections.unequal;
  }

  std::vector<weight_t> weights;
  if (request.weights == Weights::file_or_seed) {
    if (form.values.empty()) {
      weights = seed_weights(form.structure, request.seed);
      loaded.weights_from_seed = true;
    } else {
      weights = std::move(form.values);
    }
  }
  // Seed weights give both arcs of an edge the same weight, so they keep the
  // symmetry of the pattern. Thus the graph needs no second symmetry check.
  loaded.graph = Graph(std::move(form.structure), std::move(weights), KnownSymmetry{symmetric});
  warn_corrections(*log_, loaded.identity.name, loaded.corrections, keeps_values,
                   request.source.kind == SourceKind::generator);
  return loaded;
}

}  // namespace sagmal
