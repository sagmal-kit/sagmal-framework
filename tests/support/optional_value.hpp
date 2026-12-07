// The value of an optional in a test, after ASSERT_TRUE(x.has_value()).
// clang-tidy (bugprone-unchecked-optional-access) does not see the check
// inside the GoogleTest macro, so it reports each later *x and x->. This
// function checks the value again and throws, so the access is checked.

#pragma once

#include <optional>
#include <stdexcept>

namespace sagmal::testing {

template <class T>
const T& value_of(const std::optional<T>& optional) {
  if (!optional.has_value()) {
    throw std::logic_error("value_of: the optional has no value");
  }
  return *optional;
}

}  // namespace sagmal::testing
