// Faults that each sanitizer build must report, so that
// scripts/selene_rt_check.sh can show that the build's instrumentation and
// runtime work. They run in this library, as the agent's code runs in its own,
// so a report must name a frame of canary.cpp.
#pragma once

namespace selene_rt::canary {

int heap_overflow(int index);  // AddressSanitizer: heap-buffer-overflow
int use_after_free();          // AddressSanitizer: heap-use-after-free
int signed_overflow(int x);    // UndefinedBehaviorSanitizer: signed integer overflow
int leak();                    // LeakSanitizer: detected memory leaks
int data_race();               // ThreadSanitizer: data race

}  // namespace selene_rt::canary
