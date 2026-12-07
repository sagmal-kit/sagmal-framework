// The text of --version (docs/architecture.md, 13.12). The values of
// build_info() are in the file that cmake/SagmalBuildInfo.cmake writes.

#include "sagmal/core/internal/build_info.hpp"

#include <span>
#include <string>
#include <string_view>

#include "sagmal/core/internal/text.hpp"

namespace sagmal {

std::string version_text(const BuildInfo& info, std::span<const std::string_view> backends) {
  std::string out = "sagmal " + info.version + "\n";
  out += "commit " + info.commit + "\n";
  out += "compiler " + info.compiler + "\n";
  out += "build_type " + info.build_type + "\n";
  out += "kokkos " + info.kokkos_version + "\n";
  out += "backends";
  for (const std::string_view backend : backends) {
    out += ' ';
    out += backend;
  }
  out += "\nschema " + text::format_int(csv_schema) + "\n";
  return out;
}

}  // namespace sagmal
