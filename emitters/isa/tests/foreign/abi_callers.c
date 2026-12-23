/* Foreign ABI calls extracted from emitters-rs/isa/tests/abi_and_frames.rs.
 * All orchestration and assertions live in the Faber tests. */
#include <stdint.h>

typedef struct { int64_t sum; int32_t tag; } Pair;
extern Pair callee_fast(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);
extern int64_t callee_c(
    int64_t, int32_t, uint16_t, uint8_t, void *, int64_t, int32_t, uint16_t,
    uint8_t, double, float, double, float, double, float, double, float,
    float, uint16_t, double, uint8_t, int32_t, void *, int64_t
);

void call_callee_fast(Pair *out) {
    *out = callee_fast(
        101, 202, 0x1234, 0x5A, (void*)0x10002000ULL, 606, 707, 0x3456, 0x7E,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 0x2B4D, 10.625, 0x3C, 0x13572468, (void*)0xDEADBEEF0010ULL, 0x0102030405060708LL
    );
}

int64_t call_callee_c(void) {
    return callee_c(
        101, 202, 0x1234, 0x5A, (void*)0x10002000ULL, 606, 707, 0x3456, 0x7E,
        1.25, 2.5f, 3.75, 4.125f, 5.5, 6.25f, 7.875, 8.5f,
        9.75f, 0x2B4D, 10.625, 0x3C, 0x13572468, (void*)0xDEADBEEF0010ULL, 0x0102030405060708LL
    );
}
