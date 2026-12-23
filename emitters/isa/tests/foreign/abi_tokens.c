/* Observer adapted from emitters-rs/isa/tests/abi_and_frames.rs. The Faber
 * regression checks the recorded lengths; this helper makes no assertions. */
#include <stdint.h>

static int64_t true_length;
static int64_t false_length;
static int64_t none_length;
static int64_t tuple_length;

void __faber_clif_v1_set_display_tokens(void *arena, const uint8_t *t, int64_t tl,
                                       const uint8_t *f, int64_t fl,
                                       const uint8_t *n, int64_t nl,
                                       const uint8_t *u, int64_t ul) {
    (void)arena; (void)t; (void)f; (void)n; (void)u;
    true_length = tl;
    false_length = fl;
    none_length = nl;
    tuple_length = ul;
}

int64_t observed_true_length(void) { return true_length; }
int64_t observed_false_length(void) { return false_length; }
int64_t observed_none_length(void) { return none_length; }
int64_t observed_tuple_length(void) { return tuple_length; }
