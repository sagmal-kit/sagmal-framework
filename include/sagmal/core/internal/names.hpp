// The one place for all name rules of the framework.

#pragma once

#include <string_view>

namespace sagmal::names {

// [a-z0-9][a-z0-9-]{0,31}: the name of a part.
[[nodiscard]] bool is_part(std::string_view s) noexcept;
// [a-z0-9][a-z0-9_-]{0,63}: the name of a variant.
[[nodiscard]] bool is_variant(std::string_view s) noexcept;
// [A-Za-z0-9_.:=/+-]{1,128}: a case key or a record key.
[[nodiscard]] bool is_key(std::string_view s) noexcept;
// [a-z][a-z0-9_]{0,63}: a CSV column.
[[nodiscard]] bool is_column(std::string_view s) noexcept;
// [a-z][a-z0-9_]{0,31}: a counter, a phase or a --param name.
[[nodiscard]] bool is_measure(std::string_view s) noexcept;
// [a-z][a-z0-9-]{0,31}: the name of a generator.
[[nodiscard]] bool is_generator(std::string_view s) noexcept;

}  // namespace sagmal::names
