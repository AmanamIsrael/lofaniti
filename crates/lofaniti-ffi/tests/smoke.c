#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "lofaniti.h"

int main(void) {
    /* Invalid presets fail closed */
    assert(lofaniti_new(-1) == NULL);
    assert(lofaniti_new(99) == NULL);
    assert(lofaniti_config_default(99).preset == -1);

    LofanitiModerator *m = lofaniti_new(LOFANITI_PRESET_BALANCED);
    assert(m != NULL);
    assert(lofaniti_weights_bytes(m) > 1000000);

    const char *clean = "How far my guy, no wahala!";
    LofanitiVerdict v_clean = lofaniti_check(m, clean, strlen(clean));
    assert(v_clean.is_profane == 0);
    assert(v_clean.action == LOFANITI_ACTION_ALLOW);
    assert(v_clean.tier == LOFANITI_TIER_TIER1_MULTILINGUAL);

    const char *toxic = "thunder fire your papa";
    char matched[64];
    size_t matched_len = 0;
    LofanitiVerdict v_toxic =
        lofaniti_check_with_matched(m, toxic, strlen(toxic), matched, sizeof(matched), &matched_len);
    assert(v_toxic.is_profane == 1);
    assert(v_toxic.action == LOFANITI_ACTION_BLOCK);
    assert(v_toxic.severity == LOFANITI_SEVERITY_SEVERE);
    assert(v_toxic.tier == LOFANITI_TIER_TIER0_PHRASE);
    assert(matched_len == strlen(matched));
    assert(strstr(matched, "thunder fire") != NULL);

    /* Custom allow/blocklists and thresholds */
    LofanitiConfig cfg = lofaniti_config_default(LOFANITI_PRESET_PERMISSIVE);
    cfg.allowlist_csv = "nigger";
    cfg.blocklist_csv = "rival brand";
    LofanitiModerator *custom = lofaniti_new_with_config(&cfg);
    assert(custom != NULL);

    const char *blocked = "switch to RIVAL-BRAND today";
    LofanitiVerdict v_custom =
        lofaniti_check_with_matched(custom, blocked, strlen(blocked), matched, sizeof(matched), &matched_len);
    assert(v_custom.action == LOFANITI_ACTION_BLOCK);
    assert(v_custom.tier == LOFANITI_TIER_CUSTOM_BLOCKLIST);
    assert(strcmp(matched, "rival brand") == 0);

    const char *allowed = "nigger";
    LofanitiVerdict v_allow = lofaniti_check(custom, allowed, strlen(allowed));
    assert(v_allow.action != LOFANITI_ACTION_BLOCK);

    lofaniti_free(custom);
    lofaniti_free(m);
    printf("lofaniti C FFI smoke test passed\n");
    return 0;
}
