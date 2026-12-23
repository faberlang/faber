/* ABI calls adapted from emitters/isa/tests/verify.py. Inputs and result
 * validation belong to the Faber tests. */
#include <stdint.h>
#include <string.h>

typedef int32_t v4i32 __attribute__((vector_size(16)));
typedef int64_t v2i64 __attribute__((vector_size(16)));
typedef float v4f32 __attribute__((vector_size(16)));
typedef double v2f64 __attribute__((vector_size(16)));
typedef struct { v4i32 first; v4i32 second; } VPair;
typedef struct { int64_t a; int32_t b; } Pair;

void legacy_copy(void *fn, const void *src, void *dst) {
    ((void (*)(const uint8_t *, uint8_t *))fn)(src, dst);
}

void legacy_select(void *fn, const void *a, const void *b, uint8_t cond,
                   int64_t swaps, void *out) {
    v4i32 av, bv;
    memcpy(&av, a, sizeof av);
    memcpy(&bv, b, sizeof bv);
    VPair result = ((VPair (*)(v4i32, v4i32, uint8_t, int64_t))fn)(av, bv, cond, swaps);
    memcpy(out, &result, sizeof result);
}

void legacy_spill(void *fn, const void *zeros, const void *sp0, const void *sp1,
                  int32_t sel, void *out) {
    v2f64 z, s0, s1;
    v4f32 zf;
    v2i64 zi;
    memcpy(&z, zeros, sizeof z);
    memcpy(&zf, zeros, sizeof zf);
    memcpy(&zi, zeros, sizeof zi);
    memcpy(&s0, sp0, sizeof s0);
    memcpy(&s1, sp1, sizeof s1);
    v2f64 result = ((v2f64 (*)(v2f64, v2f64, v4f32, v2i64, int32_t,
                                v2f64, v2f64, v2f64, v2f64, v2f64, v2f64))fn)
        (z, z, zf, zi, sel, z, z, z, z, s0, s1);
    memcpy(out, &result, sizeof result);
}

void legacy_frame(void *fn, const void *in, void *out) {
    v2i64 x;
    memcpy(&x, in, sizeof x);
    v2i64 result = ((v2i64 (*)(v2i64))fn)(x);
    memcpy(out, &result, sizeof result);
}

void legacy_pair(void *bridge, void *target, int64_t a, int32_t b, void *out) {
    Pair result = ((Pair (*)(void *, int64_t, int32_t))bridge)(target, a, b);
    memcpy(out, &result, sizeof result);
}
