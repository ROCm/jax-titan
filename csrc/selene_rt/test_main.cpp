#include <cstdio>

#include "csrc/selene_rt/test.h"

int main() {
  using selene_rt::testing::failures;
  for (const auto& test : selene_rt::testing::tests()) {
    int before = failures();
    test.body();
    std::printf("%s %s\n", failures() == before ? "PASS" : "FAIL", test.name);
  }
  std::printf("%zu tests, %d failed checks\n", selene_rt::testing::tests().size(), failures());
  return failures() ? 1 : 0;
}
