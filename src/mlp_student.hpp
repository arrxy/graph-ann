// mlp_student.hpp - single-query forward pass of the week-4 stopping MLP (24 -> 32 -> 16 -> 2).
// Header only, no dependencies. Every buffer is a fixed-size member array, so predict() never allocates.
//
// Weights file (little endian, written by week4_models.ipynb, export stage):
//   char magic[4] = "MLPS"; int32 version = 1; int32 n_in, h1, h2, n_out   (must be 24, 32, 16, 2)
//   int32 transform[n_in]   0 = identity, 1 = log1p(max(x, 0)), 2 = log(clamp(x, 1e-6, 1e6))
//   float32 mean[n_in], inv_std[n_in]                (training-split normalisation)
//   float32 W1[h1][n_in], b1[h1], W2[h2][h1], b2[h2], W3[n_out][h2], b3[n_out]
//   float32 horizons[n_out]                          (128, 512: the H of each output head)
//
// Use in a search loop, at each checkpoint (first completed expansion after every 128 base-layer evaluations):
//   float raw[24];   // fill with the raw week-3 features, in docs/trace_schema.md order
//   if (n_results >= k && mlp.should_stop(raw, tau)) break;
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

struct MlpStudent {
    static constexpr int N_IN = 24, H1 = 32, H2 = 16, N_OUT = 2;

    int32_t transform[N_IN];
    float mean[N_IN], inv_std[N_IN];
    float W1[H1][N_IN], b1[H1], W2[H2][H1], b2[H2], W3[N_OUT][H2], b3[N_OUT];
    float inv_h[N_OUT];
    // preallocated activations
    float x[N_IN], a1[H1], a2[H2];

    bool load(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        char magic[4]; int32_t hdr[5];
        bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "MLPS", 4) == 0 &&
                  std::fread(hdr, 4, 5, f) == 5 && hdr[0] == 1 && hdr[1] == N_IN && hdr[2] == H1 &&
                  hdr[3] == H2 && hdr[4] == N_OUT;
        float hz[N_OUT];
        ok = ok && std::fread(transform, 4, N_IN, f) == N_IN && std::fread(mean, 4, N_IN, f) == N_IN &&
             std::fread(inv_std, 4, N_IN, f) == N_IN &&
             std::fread(W1, 4, H1 * N_IN, f) == (size_t)H1 * N_IN && std::fread(b1, 4, H1, f) == H1 &&
             std::fread(W2, 4, H2 * H1, f) == (size_t)H2 * H1 && std::fread(b2, 4, H2, f) == H2 &&
             std::fread(W3, 4, N_OUT * H2, f) == (size_t)N_OUT * H2 && std::fread(b3, 4, N_OUT, f) == N_OUT &&
             std::fread(hz, 4, N_OUT, f) == N_OUT;
        std::fclose(f);
        if (ok) for (int o = 0; o < N_OUT; ++o) inv_h[o] = 1.0f / hz[o];
        return ok;
    }

    // raw: 24 raw features. out: predicted gains y_H in [0, 1] (fraction of the k true neighbours newly found).
    inline void predict(const float* __restrict raw, float* __restrict out) {
        for (int i = 0; i < N_IN; ++i) {
            float v = raw[i];
            if (transform[i] == 1) v = std::log1p(v > 0.f ? v : 0.f);
            else if (transform[i] == 2) v = std::log(v < 1e-6f ? 1e-6f : (v > 1e6f ? 1e6f : v));
            x[i] = (v - mean[i]) * inv_std[i];
        }
        for (int j = 0; j < H1; ++j) {
            float s = b1[j];
            for (int i = 0; i < N_IN; ++i) s += W1[j][i] * x[i];
            a1[j] = s > 0.f ? s : 0.f;
        }
        for (int j = 0; j < H2; ++j) {
            float s = b2[j];
            for (int i = 0; i < H1; ++i) s += W2[j][i] * a1[i];
            a2[j] = s > 0.f ? s : 0.f;
        }
        for (int o = 0; o < N_OUT; ++o) {
            float s = b3[o];
            for (int i = 0; i < H2; ++i) s += W3[o][i] * a2[i];
            out[o] = 1.0f / (1.0f + std::exp(-s));
        }
    }

    // Stop when every head's predicted gain per evaluation, y_H / H, is below tau.
    // The caller also checks the k-result guard, frontier exhaustion and the work cap.
    inline bool should_stop(const float* raw, float tau) {
        float out[N_OUT];
        predict(raw, out);
        for (int o = 0; o < N_OUT; ++o)
            if (out[o] * inv_h[o] >= tau) return false;
        return true;
    }
};
