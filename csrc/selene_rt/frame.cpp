#include "csrc/selene_rt/frame.h"

#include <cstdint>

namespace selene_rt {

bool FrameDecoder::feed(std::string_view data, std::vector<std::string>& bodies,
                        std::string* error) {
  if (broken_) {
    if (error) *error = "the stream broke earlier";
    return false;
  }
  buffer_.append(data);
  size_t pos = 0;
  while (buffer_.size() - pos >= kLengthBytes) {
    uint32_t length = 0;
    for (size_t i = 0; i < kLengthBytes; i++)
      length = (length << 8) | static_cast<unsigned char>(buffer_[pos + i]);
    if (length == 0 || length > kMaxFrame) {
      broken_ = true;
      buffer_.clear();
      if (error) *error = "a frame of " + std::to_string(length) + " bytes";
      return false;
    }
    if (buffer_.size() - pos - kLengthBytes < length) break;
    bodies.emplace_back(buffer_, pos + kLengthBytes, length);
    pos += kLengthBytes + length;
  }
  buffer_.erase(0, pos);
  return true;
}

std::string encode_frame(std::string_view body) {
  std::string frame;
  frame.reserve(kLengthBytes + body.size());
  uint32_t length = static_cast<uint32_t>(body.size());
  for (int shift = 24; shift >= 0; shift -= 8) frame += static_cast<char>((length >> shift) & 0xFF);
  frame.append(body);
  return frame;
}

}  // namespace selene_rt
