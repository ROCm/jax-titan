#include "csrc/selene_rt/frame.h"

#include <string>
#include <vector>

#include "csrc/selene_rt/test.h"

using selene_rt::encode_frame;
using selene_rt::FrameDecoder;

TEST(frames_split_wherever_the_bytes_break) {
  std::vector<std::string> sent = {"a", std::string(300, 'b'),
                                   std::string(selene_rt::kMaxFrame, 'c')};
  std::string stream;
  for (const auto& body : sent) stream += encode_frame(body);
  for (size_t chunk : {1, 2, 3, 7, 4096, 1 << 20}) {
    FrameDecoder decoder;
    std::vector<std::string> got;
    std::string error;
    for (size_t i = 0; i < stream.size(); i += chunk) {
      CHECK(decoder.feed(std::string_view(stream).substr(i, chunk), got, &error));
    }
    CHECK(got == sent);
    CHECK(decoder.pending() == 0);
  }
}

TEST(a_frame_of_no_bytes_or_too_many_breaks_the_stream) {
  for (std::string length : {std::string("\0\0\0\0", 4), std::string("\0\x01\0\x01", 4),
                             std::string("\xff\xff\xff\xff", 4)}) {
    FrameDecoder decoder;
    std::vector<std::string> got;
    std::string error;
    CHECK(!decoder.feed(encode_frame("ok") + length + "rest", got, &error));
    CHECK(got.size() == 1 && error.rfind("a frame of ", 0) == 0);
    // Nothing more is taken once the stream broke.
    CHECK(!decoder.feed(encode_frame("later"), got, &error) && got.size() == 1);
  }
}

TEST(a_partial_frame_waits) {
  FrameDecoder decoder;
  std::vector<std::string> got;
  std::string frame = encode_frame("hello");
  CHECK(decoder.feed(frame.substr(0, 3), got, nullptr) && got.empty() && decoder.pending() == 3);
  CHECK(decoder.feed(frame.substr(3, 4), got, nullptr) && got.empty() && decoder.pending() == 7);
  CHECK(decoder.feed(frame.substr(7), got, nullptr) && got == std::vector<std::string>{"hello"});
}

TEST(a_frame_starts_with_its_length_big_endian) {
  CHECK(encode_frame(std::string(0x0102, 'x')).substr(0, 4) == std::string("\0\0\x01\x02", 4));
}
