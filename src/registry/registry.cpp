// The registry of variants (docs/architecture.md, 13.3).

#include "sagmal/registry/internal/registry.hpp"

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/names.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal {

namespace {}  // namespace

void Registry::add(const VariantEntry& entry) noexcept {
  // Runs before main: a problem stays as text, and main reports it (13.3).
  // Only a failed allocation can throw here, and it ends the program.
  if (entry.part == nullptr || entry.run == nullptr) {
    problems_.emplace_back("a registration has no part or no driver");
    return;
  }
  const std::string_view part = entry.part->name;
  if (!names::is_variant(entry.variant)) {
    problems_.push_back("the variant name " + text::quoted(entry.variant) + " of part " +
                        text::quoted(part) +
                        " is not valid; a variant name is [a-z0-9][a-z0-9_-]{0,63}");
    return;
  }
  for (const VariantEntry& known : entries_) {
    if (known.part->name == part && known.variant == entry.variant) {
      problems_.push_back("two variants of part " + text::quoted(part) + " have the name " +
                          text::quoted(entry.variant));
      return;
    }
  }
  entries_.push_back(entry);
}

std::span<const VariantEntry> Registry::entries() const noexcept { return entries_; }

const PartInfo* Registry::find_part(std::string_view name) const noexcept {
  const auto found = std::find_if(entries_.begin(), entries_.end(),
                                  [name](const VariantEntry& e) { return e.part->name == name; });
  return found == entries_.end() ? nullptr : found->part;
}

std::vector<const VariantEntry*> Registry::variants_of(std::string_view part) const {
  std::vector<const VariantEntry*> variants;
  for (const VariantEntry& entry : entries_) {
    if (entry.part->name == part) {
      variants.push_back(&entry);
    }
  }
  return variants;
}

const VariantEntry* Registry::find_variant(std::string_view part,
                                           std::string_view variant) const noexcept {
  for (const VariantEntry& entry : entries_) {
    if (entry.part->name == part && entry.variant == variant) {
      return &entry;
    }
  }
  return nullptr;
}

const std::vector<std::string>& Registry::problems() const noexcept { return problems_; }

Registry& registry() noexcept {
  static Registry the_registry;
  return the_registry;
}

Registration::Registration(const VariantEntry& e) noexcept { registry().add(e); }

bool is_part_name(std::string_view name) noexcept {
  return std::find(part_names.begin(), part_names.end(), name) != part_names.end();
}

std::string form_not_supplied_message(Mode mode) {
  return mode == Mode::seq ? "the variant does not supply the sequential form"
                           : "the variant does not supply the Kokkos form";
}

}  // namespace sagmal
