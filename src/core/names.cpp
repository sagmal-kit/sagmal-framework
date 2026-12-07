#include "sagmal/core/internal/names.hpp"

#include <cstddef>
#include <string_view>

namespace sagmal::names {

namespace {

bool is_lower(char c) noexcept { return c >= 'a' && c <= 'z'; }
bool is_upper(char c) noexcept { return c >= 'A' && c <= 'Z'; }
bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

// True if s has 1 .. max_length characters, the first one satisfies `first`
// and the others satisfy `rest`.
template <class First, class Rest>
bool matches(std::string_view s, std::size_t max_length, First first, Rest rest) noexcept {
  if (s.empty() || s.size() > max_length || !first(s.front())) {
    return false;
  }
  for (std::size_t i = 1; i < s.size(); ++i) {
    if (!rest(s[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool is_part(std::string_view s) noexcept {
  const auto first = [](char c) { return is_lower(c) || is_digit(c); };
  const auto rest = [](char c) { return is_lower(c) || is_digit(c) || c == '-'; };
  return matches(s, 32, first, rest);
}

bool is_variant(std::string_view s) noexcept {
  const auto first = [](char c) { return is_lower(c) || is_digit(c); };
  const auto rest = [](char c) { return is_lower(c) || is_digit(c) || c == '_' || c == '-'; };
  return matches(s, 64, first, rest);
}

bool is_key(std::string_view s) noexcept {
  const auto any = [](char c) {
    return is_lower(c) || is_upper(c) || is_digit(c) ||
           std::string_view("_.:=/+-").find(c) != std::string_view::npos;
  };
  return matches(s, 128, any, any);
}

bool is_column(std::string_view s) noexcept {
  const auto rest = [](char c) { return is_lower(c) || is_digit(c) || c == '_'; };
  return matches(s, 64, is_lower, rest);
}

bool is_measure(std::string_view s) noexcept {
  const auto rest = [](char c) { return is_lower(c) || is_digit(c) || c == '_'; };
  return matches(s, 32, is_lower, rest);
}

bool is_generator(std::string_view s) noexcept {
  const auto rest = [](char c) { return is_lower(c) || is_digit(c) || c == '-'; };
  return matches(s, 32, is_lower, rest);
}

}  // namespace sagmal::names
