//===----------------------------------------------------------------------===//
// Standalone test of the Qwen3.5 dual-chip demo, for a prompt given as token
// ids. It needs no Python, so it is the quickest way to try a bmodel.
//
//   tp2_test <bmodel> <token file> [max new tokens] [repeat]
//
// The token file holds the token ids of one prompt, separated by spaces or
// new lines. The generated token ids and the time of every stage are printed.
// The end-of-text token is not checked, so that every run is comparable.
//
// Build (chat.cpp is included here and must not be compiled on its own):
//   g++ -O2 -std=c++17 -DTP2_NO_PYBIND -I<include> -o tp2_test tp2_test.cpp
//       -L<lib> -lbmrt -lbmlib
//===----------------------------------------------------------------------===//

#ifndef TP2_NO_PYBIND
#define TP2_NO_PYBIND
#endif
#include "chat.cpp"
#include <cstdlib>
#include <fstream>
#include <sstream>

static void printStages(const std::map<std::string, double> &profile, int calls) {
  for (auto &kv : profile)
    printf("  %-26s %10.3f ms\n", kv.first.c_str(), kv.second / 1e3 / calls);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " <bmodel> <token file> [max new tokens] [repeat]\n";
    return 1;
  }
  std::ifstream f(argv[2]);
  std::vector<int> tokens;
  std::string line, word;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    while (ss >> word)
      tokens.push_back(std::atoi(word.c_str()));
  }
  int maxNew = argc > 3 ? std::atoi(argv[3]) : 32;
  int repeat = argc > 4 ? std::atoi(argv[4]) : 1;
  std::cout << "prompt: " << tokens.size() << " tokens" << std::endl;

  Qwen3_5 model;
  auto t0 = Clock::now();
  model.init({0, 1}, argv[1]);
  printf("init: %.3f s\n", usSince(t0) / 1e6);

  for (int r = 0; r < repeat; r++) {
    model.reset_profile();
    t0 = Clock::now();
    int token = model.forward_first(tokens);
    double firstMs = usSince(t0) / 1e3;
    auto prefillProfile = model.get_profile();

    model.reset_profile();
    // The end-of-text token is not checked: every run decodes the same number
    // of tokens, so the times of two runs can be compared.
    std::vector<int> answer{token};
    std::vector<double> tokenMs;
    while ((int)answer.size() < maxNew && model.history_length < model.SEQLEN) {
      t0 = Clock::now();
      token = model.forward_next();
      tokenMs.push_back(usSince(t0) / 1e3);
      answer.push_back(token);
    }
    int steps = (int)answer.size() - 1;
    double decodeMs = 0;
    for (auto t : tokenMs)
      decodeMs += t;
    printf("run %d: prefill %.3f ms; decode %d tokens, %.3f ms per token (%.2f tokens/s)",
           r, firstMs, steps, steps ? decodeMs / steps : 0.0, steps ? steps * 1e3 / decodeMs : 0.0);
    if (steps > 1) {
      std::vector<double> sorted = tokenMs;
      std::sort(sorted.begin(), sorted.end());
      printf("; per token min %.3f / median %.3f / max %.3f ms", sorted.front(),
             sorted[sorted.size() / 2], sorted.back());
    }
    printf("\n");
    if (r == 0) {
      printf("prefill stages:\n");
      printStages(prefillProfile, 1);
      printf("decode stages, per token:\n");
      printStages(model.get_profile(), std::max(steps, 1));
      printf("tokens:");
      for (auto t : answer)
        printf(" %d", t);
      printf("\n");
      fflush(stdout);
    }
  }
  return 0;
}
