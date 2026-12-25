#include <stdint.h>
#include <string.h>

typedef struct { int64_t sum; int32_t tag; } Pair;

extern Pair spilled_int_callee(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, uint16_t, int32_t, int64_t
);
extern Pair spilled_int_caller(void);

void legacy_int_caller(Pair *out) {
    *out = spilled_int_caller();
}

void legacy_int_callee(Pair *out) {
    *out = spilled_int_callee(
        101, 202, 4660, 90, (void *)(uintptr_t)268443648ULL, 606, 707, 13398,
        126, 11085, 324478056, 72623859790382856LL
    );
}

extern Pair call_with_out_param(void *arena);
extern Pair fill_out_param(
    void *arena, void *out_buf, void *err_out,
    int64_t, int32_t, uint16_t, uint8_t,
    double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);

void legacy_mixed_caller(Pair *out) {
    *out = call_with_out_param(NULL);
}

void legacy_mixed_callee(Pair *out, uint64_t *out_buf, int32_t *err_out) {
    *out = fill_out_param(
        NULL, out_buf, err_out,
        101, 202, 4660, 90,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 11085, 10.625, 60, 324478056,
        (void *)(uintptr_t)244837814042640ULL, 72623859790382856LL
    );
}

typedef int64_t (*MixedFn)(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);

static uint64_t f32_bits(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof bits);
    return (uint64_t)bits;
}

static uint64_t f64_bits(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof bits);
    return bits;
}

int64_t c_mixed_sum(
    int64_t g0, int32_t g1, uint16_t g2, uint8_t g3, void *g4, int64_t g5, int32_t g6, uint16_t g7,
    uint8_t s_g8,
    double f0, float f1, double f2, float f3, double f4, float f5, double f6, float f7,
    float s_f8, uint16_t s_g9, double s_f9, uint8_t s_g10, int32_t s_g11, void *s_ptr, int64_t s_g12
) {
    uint64_t vals[24] = {
        (uint64_t)g0, (uint64_t)(uint32_t)g1, (uint64_t)g2, (uint64_t)g3, (uint64_t)(uintptr_t)g4,
        (uint64_t)g5, (uint64_t)(uint32_t)g6, (uint64_t)g7, (uint64_t)s_g8,
        f64_bits(f0), f32_bits(f1), f64_bits(f2), f32_bits(f3),
        f64_bits(f4), f32_bits(f5), f64_bits(f6), f32_bits(f7),
        f32_bits(s_f8), (uint64_t)s_g9, f64_bits(s_f9), (uint64_t)s_g10,
        (uint64_t)(uint32_t)s_g11, (uint64_t)(uintptr_t)s_ptr, (uint64_t)s_g12
    };
    uint64_t acc = 0;
    for (int i = 0; i < 24; i++) acc += vals[i] * (uint64_t)(i + 1);
    return (int64_t)acc;
}

void *legacy_mixed_sum_ptr(void) {
    MixedFn fn = c_mixed_sum;
    return (void *)fn;
}
