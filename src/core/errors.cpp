#include "sagmal/core/internal/errors.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace sagmal {

namespace {

std::string input_message(std::string_view source, PositionKind kind, std::uint64_t position,
                          std::string_view reason) {
  std::string message(source);
  switch (kind) {
    case PositionKind::line:
      message += ':';
      message += std::to_string(position);
      message += ": ";
      break;
    case PositionKind::byte:
      message += ": byte ";
      message += std::to_string(position);
      message += ": ";
      break;
    case PositionKind::none:
      message += ": ";
      break;
  }
  message += reason;
  return message;
}

std::string io_message(std::string_view source, std::string_view reason) {
  std::string message(source);
  message += ": ";
  message += reason;
  return message;
}

}  // namespace

InputError::InputError(std::string_view source, std::string_view reason)
    : Error(input_message(source, PositionKind::none, 0, reason)) {}

InputError::InputError(std::string_view source, PositionKind kind, std::uint64_t position,
                       std::string_view reason)
    : Error(input_message(source, kind, position, reason)), kind_(kind), position_(position) {}

PositionKind InputError::kind() const noexcept { return kind_; }

std::uint64_t InputError::position() const noexcept { return position_; }

IoError::IoError(std::string_view source, std::string_view reason)
    : Error(io_message(source, reason)), reason_(reason) {}

const std::string& IoError::reason() const noexcept { return reason_; }

}  // namespace sagmal
