/* ABI-only adapters for the existing i128-ops.lir exports. All input
 * selection and result assertions belong to the Faber/LIR test. */
#include <stdint.h>

typedef __int128 i128;
typedef unsigned __int128 u128;

extern i128 i128_arith(i128 a, i128 b);
extern i128 i128_bits_cmp_conv(i128 a, i128 b);
extern void i128_ovf_sat_c(i128 a, i128 b, i128 *out_value, uint8_t *out_overflow);

static i128 from_words(uint64_t lo, uint64_t hi) {
    return (i128)(((u128)hi << 64) | lo);
}

static void to_words(i128 value, uint64_t *out) {
    u128 bits = (u128)value;
    out[0] = (uint64_t)bits;
    out[1] = (uint64_t)(bits >> 64);
}

void legacy_i128_call_arith(uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi, uint64_t *out) {
    to_words(i128_arith(from_words(alo, ahi), from_words(blo, bhi)), out);
}

void legacy_i128_call_bits(uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi, uint64_t *out) {
    to_words(i128_bits_cmp_conv(from_words(alo, ahi), from_words(blo, bhi)), out);
}

void legacy_i128_call_overflow(uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi, uint64_t *out, uint8_t *overflow) {
    i128 value = 0;
    i128_ovf_sat_c(from_words(alo, ahi), from_words(blo, bhi), &value, overflow);
    to_words(value, out);
}
