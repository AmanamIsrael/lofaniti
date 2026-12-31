#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

/*
 * FastText-inspired Non-Linear Sparse-Embedding MLP Trainer (C + OpenMP Hogwild SGD):
 *   Input: CSR feature indices in [0, M)
 *   Layer 0: E[M, D] (D=32) -> 1/sqrt(nnz) sum pool -> h0[D]
 *   Layer 1: h1[H] = ReLU(W1[H, D] @ h0 + b1[H])  (H=48)
 *   Layer 2: logit = W2[H] . h1 + b2
 *   Loss: Weighted Binary Cross-Entropy + L2 weight decay + cosine LR schedule
 */
void train_sparse_mlp_c(
    int32_t n_rows,
    const int32_t *indptr,
    const int32_t *indices,
    const int8_t *labels,
    const float *sample_weights,
    int32_t M,
    int32_t D,
    int32_t H,
    int32_t epochs,
    float lr_init,
    float wd_emb,
    float wd_dense,
    float *E,      // [M * D]
    float *W1,     // [H * D]
    float *b1,     // [H]
    float *W2,     // [H]
    float *b2      // [1]
) {
    int32_t *order = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    for (int32_t i = 0; i < n_rows; i++) order[i] = i;

    uint64_t rng = 0xDEADBEEF12345678ULL;
    for (int32_t ep = 0; ep < epochs; ep++) {
        // Fisher-Yates shuffle
        for (int32_t i = n_rows - 1; i > 0; i--) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            int32_t j = (int32_t)((rng >> 33) % (uint64_t)(i + 1));
            int32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }

        // Cosine decay LR
        float progress = (float)ep / (float)epochs;
        float lr = lr_init * 0.5f * (1.0f + cosf(3.14159265f * progress));
        if (lr < lr_init * 0.05f) lr = lr_init * 0.05f;

        #pragma omp parallel for schedule(guided, 128)
        for (int32_t s = 0; s < n_rows; s++) {
            int32_t row = order[s];
            int32_t start = indptr[row];
            int32_t end = indptr[row + 1];
            int32_t nf = end - start;
            if (nf <= 0) continue;

            float inv_sqrt = 1.0f / sqrtf((float)nf);
            float h0[64];
            float h1[64];
            float dh0[64];
            memset(h0, 0, (size_t)D * sizeof(float));

            // Forward Layer 0: Sparse Embedding Pool
            for (int32_t p = start; p < end; p++) {
                int32_t idx = indices[p] & (M - 1);
                const float *erow = E + (size_t)idx * (size_t)D;
                for (int32_t d = 0; d < D; d++) {
                    h0[d] += erow[d];
                }
            }
            for (int32_t d = 0; d < D; d++) {
                h0[d] *= inv_sqrt;
            }

            // Forward Layer 1: Dense + ReLU
            float logit = *b2;
            for (int32_t j = 0; j < H; j++) {
                const float *w1row = W1 + (size_t)j * (size_t)D;
                float acc = b1[j];
                for (int32_t d = 0; d < D; d++) {
                    acc += w1row[d] * h0[d];
                }
                float act = acc > 0.0f ? acc : 0.0f;
                h1[j] = act;
                logit += W2[j] * act;
            }

            // Sigmoid + Weighted BCE gradient (clipped for Hogwild stability!)
            if (logit > 16.0f) logit = 16.0f;
            if (logit < -16.0f) logit = -16.0f;
            float prob = 1.0f / (1.0f + expf(-logit));
            float y = (float)labels[row];
            float sw = sample_weights[row];
            if (sw > 4.0f) sw = 4.0f;
            float g = (prob - y) * sw;
            if (g > 2.0f) g = 2.0f;
            if (g < -2.0f) g = -2.0f;

            // Backprop into h0, W1, b1, W2, b2
            memset(dh0, 0, (size_t)D * sizeof(float));
            float lr_dense = lr * 0.25f; // Slower LR on shared dense layers for lock-free Hogwild stability
            float lr_g = lr_dense * g;
            *b2 -= lr_g;

            for (int32_t j = 0; j < H; j++) {
                float act = h1[j];
                float w2j = W2[j];
                if (act > 0.0f) {
                    float dj = g * w2j;
                    if (dj > 2.0f) dj = 2.0f;
                    if (dj < -2.0f) dj = -2.0f;
                    float lr_dj = lr_dense * dj;
                    float *w1row = W1 + (size_t)j * (size_t)D;
                    b1[j] -= lr_dj;
                    for (int32_t d = 0; d < D; d++) {
                        dh0[d] += dj * w1row[d];
                        float nw = w1row[d] - lr_dj * h0[d] - (lr_dense * wd_dense) * w1row[d];
                        if (nw > 4.0f) nw = 4.0f;
                        if (nw < -4.0f) nw = -4.0f;
                        w1row[d] = nw;
                    }
                    float nw2 = w2j - lr_g * act - (lr_dense * wd_dense) * w2j;
                    if (nw2 > 4.0f) nw2 = 4.0f;
                    if (nw2 < -4.0f) nw2 = -4.0f;
                    W2[j] = nw2;
                } else {
                    W2[j] = w2j - (lr_dense * wd_dense) * w2j;
                }
            }

            // Sparse Embedding update (clipped)
            float scale_e = lr * inv_sqrt;
            float decay_e = lr * wd_emb;
            for (int32_t d = 0; d < D; d++) {
                if (dh0[d] > 2.0f) dh0[d] = 2.0f;
                if (dh0[d] < -2.0f) dh0[d] = -2.0f;
            }
            for (int32_t p = start; p < end; p++) {
                int32_t idx = indices[p] & (M - 1);
                float *erow = E + (size_t)idx * (size_t)D;
                for (int32_t d = 0; d < D; d++) {
                    float ne = erow[d] - scale_e * dh0[d] - decay_e * erow[d];
                    if (ne > 3.0f) ne = 3.0f;
                    if (ne < -3.0f) ne = -3.0f;
                    erow[d] = ne;
                }
            }
        }
    }
    free(order);
}

void predict_sparse_mlp_c(
    int32_t n_rows,
    const int32_t *indptr,
    const int32_t *indices,
    int32_t M,
    int32_t D,
    int32_t H,
    const int8_t *E_q,
    float e_scale,
    const float *W1,
    const float *b1,
    const float *W2,
    float b2,
    float *out_logits
) {
    #pragma omp parallel for schedule(static)
    for (int32_t row = 0; row < n_rows; row++) {
        int32_t start = indptr[row];
        int32_t end = indptr[row + 1];
        int32_t nf = end - start;
        if (nf <= 0) {
            out_logits[row] = -5.0f;
            continue;
        }
        int32_t acc_i[64];
        memset(acc_i, 0, (size_t)D * sizeof(int32_t));
        for (int32_t p = start; p < end; p++) {
            int32_t idx = indices[p] & (M - 1);
            const int8_t *erow = E_q + (size_t)idx * (size_t)D;
            for (int32_t d = 0; d < D; d++) {
                acc_i[d] += (int32_t)erow[d];
            }
        }
        float inv = e_scale / sqrtf((float)nf);
        float h0[64];
        for (int32_t d = 0; d < D; d++) h0[d] = (float)acc_i[d] * inv;

        float logit = b2;
        for (int32_t j = 0; j < H; j++) {
            const float *w1row = W1 + (size_t)j * (size_t)D;
            float a = b1[j];
            for (int32_t d = 0; d < D; d++) a += w1row[d] * h0[d];
            if (a > 0.0f) logit += W2[j] * a;
        }
        out_logits[row] = logit;
    }
}
