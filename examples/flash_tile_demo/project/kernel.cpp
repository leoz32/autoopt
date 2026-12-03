#include "common.h"
#include <limits>
void attention(const float* q, const float* k, const float* v, const int* page_index,
               float* out, int heads, int queries, int keys, int dim, int tile) {
    // AUTOOPT BEGIN cpu_attention
    const int pages = (keys + 3) / 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int h = 0; h < heads; ++h) {
        for (int row = 0; row < queries; ++row) {
            const float* qr = q + (h * queries + row) * dim;
            float* dst = out + (h * queries + row) * dim;
            std::fill(dst, dst + dim, 0.0f);
            float maximum = -std::numeric_limits<float>::infinity(), denominator = 0.0f;
            for (int block = 0; block < keys; block += tile) {
                for (int col = block; col < std::min(keys, block + tile); ++col) {
                    const int physical = (h * pages + page_index[h * pages + col / 4]) * 4 + col % 4;
                    const float* kv = k + physical * dim;
                    const float* vv = v + physical * dim;
                    float dot = 0.0f;
                    for (int i = 0; i < dim; ++i) dot += qr[i] * kv[i];
                    const float score = dot * scale;
                    const float next = std::max(maximum, score);
                    const float alpha = std::exp(maximum - next);
                    const float beta = std::exp(score - next);
                    for (int i = 0; i < dim; ++i) dst[i] = dst[i] * alpha + beta * vv[i];
                    denominator = denominator * alpha + beta;
                    maximum = next;
                }
            }
            for (int i = 0; i < dim; ++i) dst[i] /= denominator;
        }
    }
    // AUTOOPT END cpu_attention
}
