// A stream buffer for tests of stream failures. Reading throws after a given
// number of bytes. Writing can fail. The buffer counts the calls of sync().

#pragma once

#include <cstddef>
#include <ios>
#include <limits>
#include <streambuf>
#include <string>
#include <utility>

namespace sagmal::testing {

class FailingStreambuf final : public std::streambuf {
 public:
  static constexpr std::size_t never = std::numeric_limits<std::size_t>::max();

  // Reading gives the bytes of `input`. After `fail_after` bytes, the next
  // read throws std::ios_base::failure.
  explicit FailingStreambuf(std::string input = {}, std::size_t fail_after = never)
      : input_(std::move(input)), fail_after_(fail_after) {}

  // With true, each write and each sync fails.
  void fail_writes(bool fail) noexcept { fail_writes_ = fail; }
  [[nodiscard]] const std::string& written() const noexcept { return written_; }
  [[nodiscard]] int syncs() const noexcept { return syncs_; }

 protected:
  int_type underflow() override {
    if (position_ >= fail_after_) {
      throw std::ios_base::failure("simulated read failure");
    }
    if (position_ >= input_.size()) {
      return traits_type::eof();
    }
    current_ = input_[position_++];
    setg(&current_, &current_, &current_ + 1);
    return traits_type::to_int_type(current_);
  }

  int_type overflow(int_type c) override {
    if (fail_writes_) {
      return traits_type::eof();
    }
    if (!traits_type::eq_int_type(c, traits_type::eof())) {
      written_.push_back(traits_type::to_char_type(c));
    }
    return traits_type::not_eof(c);
  }

  int sync() override {
    ++syncs_;
    return fail_writes_ ? -1 : 0;
  }

 private:
  std::string input_;
  std::size_t fail_after_;
  std::size_t position_ = 0;
  char current_ = 0;
  std::string written_;
  bool fail_writes_ = false;
  int syncs_ = 0;
};

}  // namespace sagmal::testing
