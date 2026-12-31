#ifndef LOFANITI_H
#define LOFANITI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LofanitiModerator LofanitiModerator;

typedef struct {
    uint8_t is_profane;   /* 0 = clean, 1 = profane/toxic */
    uint8_t action;       /* 0 = Allow, 1 = Flag, 2 = Block */
    uint8_t severity;     /* 0 = None, 1 = Mild, 2 = Moderate, 3 = Severe */
    uint8_t route;        /* 0 = Global, 1 = AfricanOrPidgin */
    float score;          /* calibrated probability [0.0, 1.0] */
    float tier1_margin;   /* raw Tier 1 signed margin */
    uint64_t latency_ns;  /* check latency in nanoseconds */
} LofanitiVerdict;

/* preset: 0 = Balanced, 1 = Strict, 2 = Permissive */
LofanitiModerator *lofaniti_new(int preset);
void lofaniti_free(LofanitiModerator *handle);

/* Thread-safe: call concurrently from any number of worker threads. */
LofanitiVerdict lofaniti_check(const LofanitiModerator *handle, const char *utf8_ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* LOFANITI_H */
