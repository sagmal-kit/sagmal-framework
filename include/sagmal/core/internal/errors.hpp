// The error types of the core (docs/architecture.md, section 7). The
// messages reach the students, so they name a file without its folder.

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sagmal {

// The base of all errors of the framework that come from input, files or
// the use of the runner.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The kind of position in an InputError.
enum class PositionKind : std::uint8_t { none, line, byte };

// The content of an input is broken. what():
//   none: "<source>: <reason>"
//   line: "<source>:<n>: <reason>"
//   byte: "<source>: byte <n>: <reason>"
class InputError : public Error {
 public:
  InputError(std::string_view source, std::string_view reason);
  InputError(std::string_view source, PositionKind kind, std::uint64_t position,
             std::string_view reason);

  [[nodiscard]] PositionKind kind() const noexcept;
  // The line counts from 1. The byte offset counts from 0.
  [[nodiscard]] std::uint64_t position() const noexcept;

 private:
  PositionKind kind_ = PositionKind::none;
  std::uint64_t position_ = 0;
};

// The file system or a stream failed. what(): "<source>: <reason>". The
// reasons are fixed texts; the code does not use errno.
class IoError : public Error {
 public:
  IoError(std::string_view source, std::string_view reason);

  // The reason without "<source>: ", for a message that names the source
  // in another way (13.23).
  [[nodiscard]] const std::string& reason() const noexcept;

 private:
  std::string reason_;
};

// Wrong use of the runner options or of a generator spec. The runner maps
// it to the exit code 2 (docs/architecture.md, 13.8).
class UsageError : public Error {
 public:
  using Error::Error;
};

// The environment failed: the backend or the device is absent, or Kokkos
// did not start. The runner maps it to the exit code 3
// (docs/architecture.md, 13.1; rules/layer-0/terminal-output.md).
class EnvironmentError : public Error {
 public:
  using Error::Error;
};

}  // namespace sagmal
