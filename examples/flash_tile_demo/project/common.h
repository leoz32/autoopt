#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// Inputs and outputs are FP32 row-major. K and V use pages of four keys.
// page_index maps a logical page to its physical page, independently per head.
void attention(const float* q, const float* k, const float* v, const int* page_index,
               float* out, int heads, int queries, int keys, int dim, int tile);
