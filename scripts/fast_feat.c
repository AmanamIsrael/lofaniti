#include <stdint.h>
#include <stddef.h>

static inline uint64_t fx_hash_fast(const uint8_t *data, size_t len, uint64_t seed) {
    const uint64_t K1 = 0x9E3779B97F4A7C15ULL;
    const uint64_t K2 = 0xBF58476D1CE4E5B9ULL;
    uint64_t h = 0x517CC1B727220A95ULL ^ seed;
    for (size_t i = 0; i < len; i++) {
        h = (h ^ (uint64_t)data[i]) * K1;
    }
    h ^= h >> 33;
    h *= K2;
    h ^= h >> 29;
    return h;
}

/*
 * v3 Bit-identical feature extractor matching Rust lofaniti Tier 1 & Tier 1.5:
 *   - Word unigrams (seed=1) + word bigrams (mix(prev, curr))
 *   - UTF-8 byte 3..6-grams (skipping Scunthorpe-allowlisted bytes)
 *   - Non-ASCII 9-byte n-grams (captures 3-char CJK/Devanagari/Amharic phrases at 0 cost on ASCII!)
 */
int32_t extract_features_c(
    const uint8_t *buf,
    int32_t len,
    const uint8_t *skip_ngram_mask,
    int32_t shift,
    int32_t *out_idx,
    int32_t max_out
) {
    const uint64_t K1 = 0x9E3779B97F4A7C15ULL;
    const uint64_t K2 = 0xBF58476D1CE4E5B9ULL;
    int32_t count = 0;

    // 1. Word unigrams & ordered word bigrams on buf[1 .. len-1]
    int32_t i = 1;
    int32_t end = len - 1;
    int has_prev = 0;
    uint64_t prev_h = 0;
    int has_non_ascii = 0;
    for (int32_t p = 1; p < end; p++) {
        if (buf[p] >= 0x80) { has_non_ascii = 1; break; }
    }

    while (i < end) {
        while (i < end && (buf[i] == ' ' || buf[i] == '\t' || buf[i] == '\n' || buf[i] == '\r')) i++;
        int32_t start = i;
        while (i < end && !(buf[i] == ' ' || buf[i] == '\t' || buf[i] == '\n' || buf[i] == '\r')) i++;
        int32_t wlen = i - start;
        if (wlen >= 2) {
            uint64_t hw = fx_hash_fast(buf + start, (size_t)wlen, 1ULL);
            if (count < max_out) out_idx[count++] = (int32_t)(hw >> shift);
            if (has_prev) {
                uint64_t hb = (prev_h ^ (hw * K1)) * K2;
                hb ^= hb >> 29;
                if (count < max_out) out_idx[count++] = (int32_t)(hb >> shift);
            }
            prev_h = hw;
            has_prev = 1;
        }
    }

    // 2. UTF-8 byte 3..6-grams (skip Scunthorpe-masked bytes)
    for (int32_t n = 3; n <= 6; n++) {
        if (len < n) continue;
        for (int32_t j = 0; j <= len - n; j++) {
            if (skip_ngram_mask) {
                int skip = 0;
                for (int32_t k = 0; k < n; k++) {
                    if (skip_ngram_mask[j + k]) { skip = 1; break; }
                }
                if (skip) continue;
            }
            uint64_t h = fx_hash_fast(buf + j, (size_t)n, (uint64_t)n);
            if (count < max_out) out_idx[count++] = (int32_t)(h >> shift);
        }
    }

    // 3. Non-ASCII 9-byte n-grams (captures 3-char CJK/Devanagari/Amharic insults cleanly!)
    if (has_non_ascii && len >= 9) {
        for (int32_t j = 1; j <= end - 9; j++) {
            if (buf[j] >= 0x80 && (buf[j] & 0xC0) != 0x80) { // UTF-8 char boundary!
                uint64_t h = fx_hash_fast(buf + j, 9, 9ULL);
                if (count < max_out) out_idx[count++] = (int32_t)(h >> shift);
            }
        }
    }
    return count;
}
