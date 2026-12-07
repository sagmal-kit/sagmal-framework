// The graph reader: a file or a generator, the normal form, the weights and
// the [WARN] lines (docs/architecture.md, section 3, rule 5, and section 5).

#pragma once

#include <cstdint>
#include <string>

#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/normal_form.hpp"

namespace sagmal {

enum class Direction : std::uint8_t { as_stored, undirected };
// ADR-005, point 5.
enum class Weights : std::uint8_t { none, file_or_seed };

struct GraphRequest {
  GraphSource source;
  Direction direction = Direction::undirected;
  Weights weights = Weights::none;
  std::uint64_t seed = 0;  // the seed of the run; the caller always sets it
};

// The CSV columns graph, graph_source, graph_params and graph_hash.
struct GraphIdentity {
  std::string name;  // file name without folder, or generator name
  SourceKind source = SourceKind::file;
  std::string params;      // canonical_params; empty for a file
  std::uint64_t hash = 0;  // graph_hash of the base form; CSV text: format_hex16
};

struct LoadedGraph {
  Graph graph;
  GraphIdentity identity;
  Corrections corrections;
  bool weights_from_seed = false;
};

// The [WARN] lines of the corrections of a graph (docs/architecture.md,
// 12.8), for example "graph 'g.mtx': 3 self-loops removed". A generator gets
// no line for self-loops and merged arcs. The converter of the suite uses
// the same lines (plan, step 8, DC8-5).
void warn_corrections(Log& log, const std::string& name, const Corrections& corrections,
                      bool had_values, bool generator);

// What the worker gets through its constructor (docs/architecture.md, 13.9).
class GraphReader {
 public:
  virtual ~GraphReader() = default;
  [[nodiscard]] virtual LoadedGraph read(const GraphRequest& request) const = 0;
};

class StandardGraphReader final : public GraphReader {
 public:
  StandardGraphReader(const InputOpener& opener, Log& log);
  [[nodiscard]] LoadedGraph read(const GraphRequest& request) const override;

 private:
  const InputOpener* opener_;
  Log* log_;
};

}  // namespace sagmal
