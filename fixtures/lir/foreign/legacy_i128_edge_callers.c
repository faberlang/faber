/* ABI-only adapters for existing i128-edge-cases.lir out-pointer exports.
 * Input vectors, expected values and assertions remain in Faber/LIR. */
#include <stdint.h>

typedef __int128 i128;
typedef unsigned __int128 u128;

extern void i128_sadd_ovf_out(i128, i128, i128 *, uint8_t *);
extern void i128_ssub_ovf_out(i128, i128, i128 *, uint8_t *);
extern void i128_smul_ovf_out(i128, i128, i128 *, uint8_t *);
extern void i128_uadd_ovf_out(i128, i128, i128 *, uint8_t *);
extern void i128_usub_ovf_out(i128, i128, i128 *, uint8_t *);
extern void i128_umul_ovf_out(i128, i128, i128 *, uint8_t *);

static i128 from_words(uint64_t lo, uint64_t hi) {
    return (i128)(((u128)hi << 64) | lo);
}

void legacy_i128_edge_overflow(int32_t op, uint64_t alo, uint64_t ahi,
                               uint64_t blo, uint64_t bhi,
                               uint64_t *out, uint8_t *overflow) {
    i128 a = from_words(alo, ahi), b = from_words(blo, bhi), value = 0;
    switch (op) {
    case 0: i128_sadd_ovf_out(a, b, &value, overflow); break;
    case 1: i128_ssub_ovf_out(a, b, &value, overflow); break;
    case 2: i128_smul_ovf_out(a, b, &value, overflow); break;
    case 3: i128_uadd_ovf_out(a, b, &value, overflow); break;
    case 4: i128_usub_ovf_out(a, b, &value, overflow); break;
    case 5: i128_umul_ovf_out(a, b, &value, overflow); break;
    }
    u128 bits = (u128)value;
    out[0] = (uint64_t)bits;
    out[1] = (uint64_t)(bits >> 64);
}

/* Direct-return and mixed-signature ABI adapters. These only marshal values;
 * vector selection, expected results, and assertions are Faber-owned. */
#include <string.h>
extern i128 i128_sdiv(i128, i128);
extern i128 i128_srem(i128, i128);
extern i128 i128_udiv(i128, i128);
extern i128 i128_urem(i128, i128);
extern i128 i128_shl(i128, i128);
extern i128 i128_lshr(i128, i128);
extern i128 i128_ashr(i128, i128);
extern int32_t i128_cmp_mask(i128, i128);
extern void i128_const_extremes(i128 *);
extern void i128_sext_all(int8_t, int16_t, int32_t, int64_t, i128 *);
extern void i128_zext_all(uint8_t, uint16_t, uint32_t, uint64_t, i128 *);
extern void i128_trunc_all(i128, uint8_t *, uint16_t *, uint32_t *, uint64_t *);
extern double i128_sitofp_f64(i128);
extern float i128_sitofp_f32(i128);
extern double i128_uitofp_f64(i128);
extern float i128_uitofp_f32(i128);
extern i128 f64_to_i128_he(double);
extern i128 f64_to_i128_fl(double);
extern i128 f64_to_i128_ce(double);
extern i128 f64_to_i128_tr(double);
extern i128 f32_to_i128_he(float);
extern i128 f64_to_u128_he(double);
extern i128 f64_to_u128_fl(double);
extern i128 f64_to_u128_ce(double);
extern i128 f64_to_u128_tr(double);
extern i128 f32_to_u128_he(float);
extern i128 i128_spilled_callee(int64_t, i128, i128, i128, i128, i128, int64_t);
extern i128 i128_spilled_caller(void);
extern i128 i128_swap_loop(i128, i128, int64_t);

static void to_words(i128 value, uint64_t *out) {
    u128 bits = (u128)value;
    out[0] = (uint64_t)bits;
    out[1] = (uint64_t)(bits >> 64);
}

void legacy_i128_edge_binary(int32_t op, uint64_t alo, uint64_t ahi,
                             uint64_t blo, uint64_t bhi, uint64_t *out) {
    i128 a = from_words(alo, ahi), b = from_words(blo, bhi), result = 0;
    switch (op) {
    case 0: result = i128_sdiv(a, b); break;
    case 1: result = i128_srem(a, b); break;
    case 2: result = i128_udiv(a, b); break;
    case 3: result = i128_urem(a, b); break;
    case 4: result = i128_shl(a, b); break;
    case 5: result = i128_lshr(a, b); break;
    case 6: result = i128_ashr(a, b); break;
    }
    to_words(result, out);
}

int32_t legacy_i128_edge_cmp(uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi) {
    return i128_cmp_mask(from_words(alo, ahi), from_words(blo, bhi));
}

void legacy_i128_edge_constants(uint64_t *out) {
    i128_const_extremes((i128 *)out);
}

void legacy_i128_edge_extend(int32_t uns, uint64_t a, uint64_t b,
                             uint64_t c, uint64_t d, uint64_t *out) {
    if (uns) i128_zext_all((uint8_t)a, (uint16_t)b, (uint32_t)c, d, (i128 *)out);
    else i128_sext_all((int8_t)a, (int16_t)b, (int32_t)c, (int64_t)d, (i128 *)out);
}

void legacy_i128_edge_truncate(uint64_t lo, uint64_t hi, uint8_t *p8,
                               uint16_t *p16, uint32_t *p32, uint64_t *p64) {
    i128_trunc_all(from_words(lo, hi), p8, p16, p32, p64);
}

uint64_t legacy_i128_edge_to_float(int32_t op, uint64_t lo, uint64_t hi) {
    i128 value = from_words(lo, hi);
    if (op == 0 || op == 2) {
        double result = op == 0 ? i128_sitofp_f64(value) : i128_uitofp_f64(value);
        uint64_t bits;
        memcpy(&bits, &result, sizeof(bits));
        return bits;
    }
    float result = op == 1 ? i128_sitofp_f32(value) : i128_uitofp_f32(value);
    uint32_t bits;
    memcpy(&bits, &result, sizeof(bits));
    return bits;
}

void legacy_i128_edge_from_float(int32_t op, uint64_t bits, uint64_t *out) {
    double d;
    uint32_t low = (uint32_t)bits;
    float f;
    i128 value = 0;
    memcpy(&d, &bits, sizeof(d));
    memcpy(&f, &low, sizeof(f));
    switch (op) {
    case 0: value = f64_to_i128_he(d); break;
    case 1: value = f64_to_i128_fl(d); break;
    case 2: value = f64_to_i128_ce(d); break;
    case 3: value = f64_to_i128_tr(d); break;
    case 4: value = f32_to_i128_he(f); break;
    case 5: value = f64_to_u128_he(d); break;
    case 6: value = f64_to_u128_fl(d); break;
    case 7: value = f64_to_u128_ce(d); break;
    case 8: value = f64_to_u128_tr(d); break;
    case 9: value = f32_to_u128_he(f); break;
    }
    to_words(value, out);
}

void legacy_i128_edge_spilled(int64_t p0, const uint64_t *args, int64_t p6,
                               uint64_t *out, uint64_t *caller_out) {
    i128 result = i128_spilled_callee(p0, from_words(args[0], args[1]),
        from_words(args[2], args[3]), from_words(args[4], args[5]),
        from_words(args[6], args[7]), from_words(args[8], args[9]), p6);
    to_words(result, out);
    to_words(i128_spilled_caller(), caller_out);
}

void legacy_i128_edge_swap(uint64_t alo, uint64_t ahi, uint64_t blo,
                            uint64_t bhi, int64_t count, uint64_t *out) {
    to_words(i128_swap_loop(from_words(alo, ahi), from_words(blo, bhi), count), out);
}
