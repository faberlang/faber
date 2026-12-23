/* ABI-only helpers copied from emitters-rs/isa/tests/abi_and_frames.rs.
 * Test orchestration and assertions live in Faber. */
#include <stdint.h>
#include <string.h>

static uint64_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint64_t)b; }
static uint64_t f64_bits(double v) { uint64_t b; memcpy(&b, &v, 8); return b; }

int64_t c_mixed_checksum(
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

/* The original check is specific to AArch64's stack pointer spelling. */
#if defined(__aarch64__)
int64_t check_sp_align(void) {
    uintptr_t sp_val;
    __asm__ volatile("mov %0, sp" : "=r"(sp_val));
    return (sp_val & 15) == 0 ? 1 : -999999;
}
#endif

/* Callback targets copied from emitters-rs/isa/tests/m1_3b_ops.rs. */
typedef float v4f32 __attribute__((vector_size(16)));
typedef struct { v4f32 v; int32_t tag; } VecPair;
typedef int64_t (*MixedFn)(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);
typedef int64_t (*UnaryFn)(int64_t);
typedef VecPair (*VecFn)(v4f32, int32_t);

static VecPair vec_pair_target(v4f32 v, int32_t tag) {
    VecPair out;
    out.v = (v4f32){ v[3], v[2], v[1], v[0] };
    out.tag = tag + 100;
    return out;
}
static int64_t op_add3(int64_t x) { return x + 3; }
static int64_t op_mul5(int64_t x) { return x * 5; }
static int64_t op_sub1(int64_t x) { return x - 1; }

/* The mixed target has the same body and signature as c_mixed_checksum. */
MixedFn get_c_mixed_checksum(void) { return c_mixed_checksum; }
MixedFn m13_mixed_target_ptr(void) { return c_mixed_checksum; }
VecFn m13_vec_target_ptr(void) { return vec_pair_target; }
UnaryFn m13_add3_ptr(void) { return op_add3; }
UnaryFn m13_mul5_ptr(void) { return op_mul5; }
UnaryFn m13_sub1_ptr(void) { return op_sub1; }
