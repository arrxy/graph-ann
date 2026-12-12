// mlp_bench.cpp - checks the C++ MLP against PyTorch and times single-query forward passes.
// Build: g++ -O3 -march=native -std=c++17 mlp_bench.cpp -o mlp_bench
// Run:   ./mlp_bench weights.bin feats.f32 expected.f32 n_rows passes out.json
//   feats.f32: n_rows x 24 raw features (float32), expected.f32: n_rows x 2 PyTorch outputs.
#include "mlp_student.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <vector>

static std::vector<float> read_f32(const char* p, size_t n) {
    std::vector<float> v(n);
    FILE* f = std::fopen(p, "rb");
    if (!f || std::fread(v.data(), 4, n, f) != n) { std::fprintf(stderr, "cannot read %s\n", p); std::exit(2); }
    std::fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 7) { std::fprintf(stderr, "usage: mlp_bench weights feats expected n passes out.json\n"); return 2; }
    static MlpStudent mlp;
    if (!mlp.load(argv[1])) { std::fprintf(stderr, "bad weights file %s\n", argv[1]); return 2; }
    const size_t n = std::atol(argv[4]); const int passes = std::atoi(argv[5]);
    const int NI = MlpStudent::N_IN, NO = MlpStudent::N_OUT;
    auto X = read_f32(argv[2], n * NI), E = read_f32(argv[3], n * NO);

    // 1. correctness against the PyTorch model
    double max_err = 0; float out[NO];
    for (size_t r = 0; r < n; ++r) {
        mlp.predict(&X[r * NI], out);
        for (int o = 0; o < NO; ++o) max_err = std::max(max_err, (double)std::fabs(out[o] - E[r * NO + o]));
    }

    // 2. timing: one call per checkpoint, as in the search loop. Blocks of 1,000 calls keep timer overhead out.
    const size_t BLOCK = 1000; std::vector<double> ns_per_call; volatile float sink = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t s = 0; s + BLOCK <= n; s += BLOCK) {
            auto t0 = std::chrono::steady_clock::now();
            for (size_t r = s; r < s + BLOCK; ++r) { mlp.predict(&X[r * NI], out); sink = sink + out[0]; }
            auto t1 = std::chrono::steady_clock::now();
            ns_per_call.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / BLOCK);
        }
    }
    std::sort(ns_per_call.begin(), ns_per_call.end());
    double mean = 0; for (double v : ns_per_call) mean += v; mean /= ns_per_call.size();
    auto q = [&](double f) { return ns_per_call[(size_t)(f * (ns_per_call.size() - 1))]; };
    FILE* f = std::fopen(argv[6], "w");
    std::fprintf(f, "{\"rows\": %zu, \"passes\": %d, \"max_abs_err\": %.3e, \"ns_mean\": %.2f, \"ns_median\": %.2f, \"ns_p95\": %.2f}\n",
                 n, passes, max_err, mean, q(0.5), q(0.95));
    std::fclose(f);
    std::printf("max |cpp - torch| = %.3e, forward pass %.1f ns mean, %.1f ns median, %.1f ns p95\n",
                max_err, mean, q(0.5), q(0.95));
    return max_err <= 1e-5 ? 0 : 1;
}
