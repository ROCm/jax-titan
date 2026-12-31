// libFuzzer: the agent's reading of a trainer's stream, from bytes to checked
// records and the policy that takes them. The first byte sets the size of the
// chunks the stream arrives in, so that frames break at varied points.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "csrc/selene_rt/frame.h"
#include "csrc/selene_rt/json.h"
#include "csrc/selene_rt/record.h"
#include "csrc/selene_rt/supervisor.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0) return 0;
  const selene_rt::Identity identity{"r1", 2, "d1", 1};
  selene_rt::FrameDecoder decoder;
  selene_rt::Supervisor supervisor(identity, selene_rt::Deadlines{}, 0);
  std::string_view stream(reinterpret_cast<const char*>(data) + 1, size - 1);
  size_t chunk = 1 + data[0] % 64;
  for (size_t i = 0; i < stream.size(); i += chunk) {
    std::vector<std::string> bodies;
    std::string error;
    if (!decoder.feed(stream.substr(i, chunk), bodies, &error)) break;
    for (const std::string& body : bodies) {
      std::optional<selene_rt::Record> record = selene_rt::parse_record(body, &error);
      bool forward = false;
      if (record) {
        supervisor.accept(*record, static_cast<int64_t>(i), &forward);
        supervisor.overdue(static_cast<int64_t>(i));
      }
      // Whatever the stream held, the agent's own records stay records.
      std::string why;
      selene_rt::append_json_string(why, error);
      std::string mine = selene_rt::agent_record(identity, 0, supervisor.checked(), "fault",
                                                 "{\"why\":" + why + "}", 0, 0);
      if (!selene_rt::parse_json(mine, nullptr)) __builtin_trap();
    }
  }
  selene_rt::parse_json(stream, nullptr);
  return 0;
}
