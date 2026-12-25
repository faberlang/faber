#include <stdint.h>

int64_t polyglot_c_step(int64_t x, int64_t y) {
    uint64_t ux = (uint64_t)x;
    uint64_t uy = (uint64_t)y;
    uint64_t mixed = (ux * UINT64_C(37)) + (uy ^ UINT64_C(0x1357));
    mixed ^= (ux >> 3) + (uy << 2);
    return (int64_t)mixed;
}

int64_t polyglot_c_fold(int64_t n) {
    uint64_t acc = UINT64_C(11);
    int64_t limit = (n < 0) ? 0 : ((n > 64) ? 64 : n);
    for (int64_t i = 1; i <= limit; i++) {
        uint64_t ui = (uint64_t)i;
        acc = (acc * UINT64_C(5)) + (ui ^ (acc >> 4));
    }
    return (int64_t)acc;
}
