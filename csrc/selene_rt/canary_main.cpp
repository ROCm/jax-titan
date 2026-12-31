// selene_rt_canary FAULT: makes one fault of canary.h. Under the sanitizer that
// should catch it, the process ends with the sanitizer's report; exit status 0
// means that nothing caught it.
#include <climits>
#include <cstdio>
#include <string_view>

#include "csrc/selene_rt/canary.h"

int main(int argc, char** argv) {
  std::string_view fault = argc > 1 ? argv[1] : "";
  if (fault == "heap_overflow") {
    selene_rt::canary::heap_overflow(4);
  } else if (fault == "use_after_free") {
    selene_rt::canary::use_after_free();
  } else if (fault == "signed_overflow") {
    selene_rt::canary::signed_overflow(INT_MAX);
  } else if (fault == "leak") {
    selene_rt::canary::leak();
  } else if (fault == "data_race") {
    selene_rt::canary::data_race();
  } else {
    std::fprintf(stderr,
                 "usage: selene_rt_canary heap_overflow|use_after_free|signed_overflow|leak|"
                 "data_race\n");
    return 2;
  }
  return 0;
}
