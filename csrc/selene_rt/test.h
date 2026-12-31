// A test harness without dependencies, for the agent's unit tests: TEST(name)
// declares a test, CHECK records a failure and goes on, and test_main.cpp runs
// every test of the binary and fails when one failed.
#pragma once

#include <cstdio>
#include <vector>

namespace selene_rt::testing {

struct Test {
  const char* name;
  void (*body)();
};

inline std::vector<Test>& tests() {
  static std::vector<Test> all;
  return all;
}

inline int& failures() {
  static int count = 0;
  return count;
}

struct Register {
  Register(const char* name, void (*body)()) { tests().push_back({name, body}); }
};

}  // namespace selene_rt::testing

#define TEST(name)                                                                 \
  static void test_##name();                                                       \
  static ::selene_rt::testing::Register register_##name(#name, test_##name);       \
  static void test_##name()

#define CHECK(condition)                                                           \
  do {                                                                             \
    if (!(condition)) {                                                            \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
      ::selene_rt::testing::failures()++;                                          \
    }                                                                              \
  } while (0)
