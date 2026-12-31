#include "csrc/selene_rt/canary.h"

#include <thread>

namespace selene_rt::canary {
namespace {

// Keeps the compiler from proving the faults away.
volatile int sink;
int* volatile lost;

}  // namespace

__attribute__((noinline)) int heap_overflow(int index) {
  int* values = new int[4]();
  sink = values[index];
  delete[] values;
  return sink;
}

__attribute__((noinline)) int use_after_free() {
  int* values = new int[4]();
  delete[] values;
  sink = values[1];
  return sink;
}

__attribute__((noinline)) int signed_overflow(int x) {
  sink = x + 1;
  return sink;
}

__attribute__((noinline)) int leak() {
  lost = new int[64]();
  lost = nullptr;
  return 0;
}

__attribute__((noinline)) int data_race() {
  int shared = 0;
  auto add = [&shared] {
    for (int i = 0; i < 100000; i++) shared++;
  };
  std::thread first(add), second(add);
  first.join();
  second.join();
  sink = shared;
  return sink;
}

}  // namespace selene_rt::canary
