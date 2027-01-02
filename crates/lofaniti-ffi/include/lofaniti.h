#ifndef LOFANITI_H
#define LOFANITI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LofanitiModerator LofanitiModerator;

/* Policy preset values for lofaniti_new / LofanitiConfig.preset */
#define LOFANITI_PRESET_BALANCED   0
#define LOFANITI_PRESET_STRICT     1
#define LOFANITI_PRESET_PERMISSIVE 2

/* Action values for LofanitiVerdict.action */
#define LOFANITI_ACTION_ALLOW 0
#define LOFANITI_ACTION_FLAG  1
#define LOFANITI_ACTION_BLOCK 2

/* Severity values for LofanitiVerdict.severity */
#define LOFANITI_SEVERITY_NONE     0
#define LOFANITI_SEVERITY_MILD     1
#define LOFANITI_SEVERITY_MODERATE 2
#define LOFANITI_SEVERITY_SEVERE   3

/* Tier values for LofanitiVerdict.tier */
#define LOFANITI_TIER_CUSTOM_BLOCKLIST   0
#define LOFANITI_TIER_TIER0_WORD         1
#define LOFANITI_TIER_TIER0_PHRASE       2
#define LOFANITI_TIER_TIER0_OBFUSCATION  3
#define LOFANITI_TIER_TIER1_MULTILINGUAL 4

/* Route values for LofanitiVerdict.route */
#define LOFANITI_ROUTE_GLOBAL            0
#define LOFANITI_ROUTE_AFRICAN_OR_PIDGIN 1

typedef struct {
    uint8_t is_profane;   /* 0 = clean, 1 = profane/toxic */
    uint8_t action;       /* LOFANITI_ACTION_* */
    uint8_t severity;     /* LOFANITI_SEVERITY_* */
    uint8_t tier;         /* LOFANITI_TIER_* */
    uint8_t route;        /* LOFANITI_ROUTE_* */
    uint8_t _reserved[3]; /* zero padding */
    float score;          /* calibrated probability [0.0, 1.0] */
    float tier1_margin;   /* raw Tier 1 signed margin */
    uint64_t latency_ns;  /* check latency in nanoseconds */
} LofanitiVerdict;

typedef struct {
    int preset;                /* LOFANITI_PRESET_* */
    float flag_threshold;      /* < 0.0f uses the preset default */
    float block_threshold;     /* < 0.0f uses the preset default */
    int enable_tier0;          /* 0 = off, non-zero = on */
    const char *allowlist_csv; /* optional NUL-terminated comma-separated terms, or NULL */
    const char *blocklist_csv; /* optional NUL-terminated comma-separated terms, or NULL */
} LofanitiConfig;

/* Return default config for preset. Sets preset = -1 when preset is invalid. */
LofanitiConfig lofaniti_config_default(int preset);

/* Create a thread-safe Moderator handle with embedded weights. Returns NULL on invalid preset. */
LofanitiModerator *lofaniti_new(int preset);

/* Create a Moderator with custom thresholds and allow/blocklists. Returns NULL on invalid config. */
LofanitiModerator *lofaniti_new_with_config(const LofanitiConfig *config);

/* Load weights from a directory (`terms.tsv`, `tier1_1m.bin`, `router_8k.bin`).
 * `config` may be NULL for balanced defaults. Returns NULL on error. */
LofanitiModerator *lofaniti_new_from_dir(const char *weights_dir, const LofanitiConfig *config);

void lofaniti_free(LofanitiModerator *handle);

/* Total size of loaded weights in bytes, or 0 if handle is NULL. */
size_t lofaniti_weights_bytes(const LofanitiModerator *handle);

/* Thread-safe: call concurrently from any number of worker threads. */
LofanitiVerdict lofaniti_check(const LofanitiModerator *handle, const char *utf8_ptr, size_t len);

/* Same as lofaniti_check, also writing the matched term (if any) into matched_buf as a
 * NUL-terminated UTF-8 string (truncated on a char boundary if needed). If matched_len_out
 * is non-NULL, writes the full UTF-8 byte length of the matched term (0 when none matched). */
LofanitiVerdict lofaniti_check_with_matched(
    const LofanitiModerator *handle,
    const char *utf8_ptr,
    size_t len,
    char *matched_buf,
    size_t matched_cap,
    size_t *matched_len_out
);

#ifdef __cplusplus
}
#endif

#endif /* LOFANITI_H */
