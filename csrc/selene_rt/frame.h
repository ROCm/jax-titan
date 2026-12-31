// The frames of jax_titan.runtime.events: four bytes of the body's length,
// big-endian, then the body, of 1 to kMaxFrame bytes.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace selene_rt {

constexpr size_t kLengthBytes = 4;
constexpr size_t kMaxFrame = 1 << 16;

// Splits a byte stream into frame bodies.
class FrameDecoder {
 public:
  // Appends `data` and moves the body of every frame it completes to `bodies`.
  // Returns false, with `*error` set, on a length of 0 or more than kMaxFrame;
  // the stream is then broken and the decoder takes nothing more.
  bool feed(std::string_view data, std::vector<std::string>& bodies, std::string* error);

  // Bytes of a frame not yet complete.
  size_t pending() const { return buffer_.size(); }

 private:
  std::string buffer_;
  bool broken_ = false;
};

// The frame of `body`, which holds 1 to kMaxFrame bytes.
std::string encode_frame(std::string_view body);

}  // namespace selene_rt
