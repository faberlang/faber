/* ------------------------------------------------------------------------ */
/* Exact integers                                                           */
/* ------------------------------------------------------------------------ */

/* Every operand of these helpers is an `int64_t`, a literal of at most
 * `UINT64_MAX`, or a capped result, so a sum or difference of two cannot
 * overflow `faber_i128`; a product can, hence the builtin. */
static inline faber_i128 faber_cap(faber_i128 value) {
    if (value < INT64_MIN || value > (faber_i128)UINT64_MAX) {
        faber_trap("numerus overflow");
    }
    return value;
}

static inline faber_i128 faber_add(faber_i128 a, faber_i128 b) {
    return faber_cap(a + b);
}

static inline faber_i128 faber_sub(faber_i128 a, faber_i128 b) {
    return faber_cap(a - b);
}

/* Advance an exact range counter only when the next value still satisfies its
 * endpoint test. Avoiding a terminal, out-of-range update is observable for a
 * range that ends at INT64_MIN or INT64_MAX: the runner checks the next loop
 * condition without trapping on a value the body never visits. Bounds and
 * the positive stride are already validated and lie inside the integer cap, so
 * their distance fits safely in faber_i128. */
static inline faber_i128 faber_range_advance(faber_i128 current, faber_i128 end,
                                            faber_i128 step, bool ascending,
                                            bool inclusive, bool *done) {
    faber_i128 distance = ascending ? end - current : current - end;
    if ((inclusive && step > distance) || (!inclusive && step >= distance)) {
        *done = true;
        return current;
    }
    return ascending ? faber_add(current, step) : faber_sub(current, step);
}

/* The all-i64 form computes the candidate with checked builtins. Overflow is
 * necessarily terminal: the endpoint is also an int64_t and the positive step
 * moves away from it. Holding the current value matches the exact helper. */
static inline int64_t faber_range_advance_i64(int64_t current, int64_t end,
                                              int64_t step, bool ascending,
                                              bool inclusive, bool *done) {
    int64_t next;
    bool overflow = ascending ? __builtin_add_overflow(current, step, &next)
                              : __builtin_sub_overflow(current, step, &next);
    if (overflow || (ascending ? (inclusive ? next > end : next >= end)
                               : (inclusive ? next < end : next <= end))) {
        *done = true;
        return current;
    }
    return next;
}

static inline faber_i128 faber_mul(faber_i128 a, faber_i128 b) {
    faber_i128 product;
    if (__builtin_mul_overflow(a, b, &product)) {
        faber_trap("numerus overflow");
    }
    return faber_cap(product);
}

/* Floor division. Operands lie in the cap, so the quotient does too (the
 * extreme is -2^63 / -1 = 2^63). */
static inline faber_i128 faber_div(faber_i128 a, faber_i128 b) {
    faber_i128 quotient;
    if (b == 0) {
        faber_trap("numerus division failed");
    }
    quotient = a / b;
    if (a % b != 0 && ((a < 0) != (b < 0))) {
        quotient -= 1;
    }
    return quotient;
}

/* Floor remainder: the divisor's sign. */
static inline faber_i128 faber_rem(faber_i128 a, faber_i128 b) {
    return a - b * faber_div(a, b);
}

/* Integer comparisons over the exact window. A helper rather than a bare C
 * operator so a provably-constant comparison (`a > -1` where `a` is `u8`)
 * does not trip `-Wtype-limits`; the helper is also the exact model's. */
static inline bool faber_int_lt(faber_i128 a, faber_i128 b) { return a < b; }
static inline bool faber_int_gt(faber_i128 a, faber_i128 b) { return a > b; }
static inline bool faber_int_le(faber_i128 a, faber_i128 b) { return a <= b; }
static inline bool faber_int_ge(faber_i128 a, faber_i128 b) { return a >= b; }
static inline bool faber_int_eq(faber_i128 a, faber_i128 b) { return a == b; }
static inline bool faber_int_ne(faber_i128 a, faber_i128 b) { return a != b; }

/* The same operations modulo 2^128 (the `faber_u128` ring): a `wrapping<W>`
 * intermediate is the true value modulo 2^W, and reducing modulo 2^128 first
 * is compatible with the later store's modulo-2^W reduction for every
 * operation that is a ring homomorphism. No operation traps except a zero
 * divisor. */
static inline faber_i128 faber_add_wide(faber_i128 a, faber_i128 b) {
    return (faber_i128)((faber_u128)a + (faber_u128)b);
}

static inline faber_i128 faber_sub_wide(faber_i128 a, faber_i128 b) {
    return (faber_i128)((faber_u128)a - (faber_u128)b);
}

static inline faber_i128 faber_mul_wide(faber_i128 a, faber_i128 b) {
    return (faber_i128)((faber_u128)a * (faber_u128)b);
}

static inline faber_i128 faber_div_wide(faber_i128 a, faber_i128 b) {
    faber_i128 quotient;
    if (b == 0) {
        /* A word division by zero is a modular failure, never the checked
         * numerus one: the runner's single wrapping-divisor text. */
        faber_trap("modulus division failed");
    }
    quotient = a / b;
    if (a % b != 0 && ((a < 0) != (b < 0))) {
        quotient -= 1;
    }
    return quotient;
}

static inline faber_i128 faber_rem_wide(faber_i128 a, faber_i128 b) {
    return faber_sub_wide(a, faber_mul_wide(b, faber_div_wide(a, b)));
}

static inline faber_i128 faber_bit_not_wide(faber_i128 value) {
    return ~value;
}

static inline faber_i128 faber_bit_and_wide(faber_i128 a, faber_i128 b) {
    return a & b;
}

static inline faber_i128 faber_bit_or_wide(faber_i128 a, faber_i128 b) {
    return a | b;
}

static inline faber_i128 faber_bit_xor_wide(faber_i128 a, faber_i128 b) {
    return a ^ b;
}

static inline faber_i128 faber_shl_wide(faber_i128 value, faber_i128 count) {
    if (count < 0) {
        faber_trap("negative shift count");
    }
    if (count >= 128) {
        return 0;
    }
    return (faber_i128)((faber_u128)value << (int)count);
}

static inline faber_i128 faber_shr_wide(faber_i128 value, faber_i128 count) {
    if (count < 0) {
        faber_trap("negative shift count");
    }
    if (count >= 127) {
        return value < 0 ? -1 : 0;
    }
    return value >> (int)count;
}

/* Bitwise `∧ ∨ ⊻` and `¬`. Two's complement on the exact window can leave the
 * cap (`i64::MIN ^ u64::MAX`), so the result is range-checked like every other
 * exact operation. Mirrors `faber::exact::int(Some(a & b))` and friends. */
static inline faber_i128 faber_bit_and(faber_i128 a, faber_i128 b) {
    return faber_cap(a & b);
}

static inline faber_i128 faber_bit_or(faber_i128 a, faber_i128 b) {
    return faber_cap(a | b);
}

static inline faber_i128 faber_bit_xor(faber_i128 a, faber_i128 b) {
    return faber_cap(a ^ b);
}

static inline faber_i128 faber_bit_not(faber_i128 value) {
    return faber_cap(~value);
}

/* Unmasked shifts, the exact model (`faber::exact::shl` / `shr`): a negative
 * count traps, a left shift past `2^64` traps, a right shift of 127 or more
 * fills with the sign. Only `value == 0` needs no cap check. */
static inline faber_i128 faber_shl(faber_i128 value, faber_i128 count) {
    faber_i128 product;
    if (count < 0) {
        faber_trap("negative shift count");
    }
    if (value == 0) {
        return 0;
    }
    if (count > 64) {
        faber_trap("numerus overflow");
    }
    if (__builtin_mul_overflow(value, (faber_i128)1 << (int)count, &product)) {
        faber_trap("numerus overflow");
    }
    return faber_cap(product);
}

static inline faber_i128 faber_shr(faber_i128 value, faber_i128 count) {
    if (count < 0) {
        faber_trap("negative shift count");
    }
    if (count >= 127) {
        return value < 0 ? -1 : 0;
    }
    return value >> (int)count;
}

/* Raw bits shift inside their unsigned cell: unlike integer shifts, a count
 * at least the cell width yields zero. The bound is checked before casting
 * the count, so no C shift reaches or exceeds the width (undefined behavior). */
#define FABER_BITS_SHIFTS(NAME, TYPE, WIDTH)                                         \
    static inline TYPE faber_bits_shl_##NAME(TYPE value, faber_i128 count) {          \
        if (count < 0) {                                                             \
            faber_trap("negative shift count");                                     \
        }                                                                            \
        if (count >= (faber_i128)(WIDTH)) {                                          \
            return (TYPE)0;                                                          \
        }                                                                            \
        return (TYPE)(value << (unsigned)count);                                     \
    }                                                                                \
    static inline TYPE faber_bits_shr_##NAME(TYPE value, faber_i128 count) {          \
        if (count < 0) {                                                             \
            faber_trap("negative shift count");                                     \
        }                                                                            \
        if (count >= (faber_i128)(WIDTH)) {                                          \
            return (TYPE)0;                                                          \
        }                                                                            \
        return (TYPE)(value >> (unsigned)count);                                     \
    }

FABER_BITS_SHIFTS(b8, uint8_t, 8)
FABER_BITS_SHIFTS(b16, uint16_t, 16)
FABER_BITS_SHIFTS(b32, uint32_t, 32)
FABER_BITS_SHIFTS(b64, uint64_t, 64)

#undef FABER_BITS_SHIFTS

/* `≈` / `≉` between integers: `10^9 · |a − b| ≤ max(|a|, |b|)` over the exact
 * values, never through a float. Mirrors `faber::exact::approx_int`. */
static inline bool faber_approx_int(faber_i128 a, faber_i128 b) {
    faber_i128 a_abs = a < 0 ? -a : a;
    faber_i128 b_abs = b < 0 ? -b : b;
    faber_i128 larger = a_abs >= b_abs ? a_abs : b_abs;
    faber_i128 difference = a - b;
    if (difference < 0) {
        difference = -difference;
    }
    return (faber_i128)1000000000 * difference <= larger;
}

static inline faber_i128 faber_abs(faber_i128 value) {
    /* The runner's integer method keeps i64::MIN in the signed int cell. */
    if (value == INT64_MIN) {
        return value;
    }
    return value < 0 ? faber_cap(-value) : value;
}

static inline faber_i128 faber_sign(faber_i128 value) {
    return (faber_i128)((value > 0) - (value < 0));
}

static inline faber_i128 faber_min_i128(faber_i128 a, faber_i128 b) {
    return a < b ? a : b;
}

static inline faber_i128 faber_max_i128(faber_i128 a, faber_i128 b) {
    return a > b ? a : b;
}

static inline faber_i128 faber_pow(faber_i128 base, faber_i128 exponent) {
    faber_i128 accumulator = 1;
    if (exponent < 0) {
        faber_abort("numerus potentia failed: negative exponent");
    }
    while (exponent > 0) {
        if (exponent % 2 != 0) {
            accumulator = faber_mul(accumulator, base);
        }
        exponent /= 2;
        if (exponent > 0) {
            base = faber_mul(base, base);
        }
    }
    return accumulator;
}

/* Narrowing an exact value to its own expression type where typecheck put no
 * store node, because its range rule proved the result fits (`big + 1 - 1`
 * is `int` though `big + 1` is not). The check cannot fail on a proven
 * range; it stays so a wrong proof traps instead of truncating. Same text as
 * the Rust runtime's `faber::exact::fit`. */
static inline int64_t faber_fit_i64(faber_i128 value) {
    if (value < INT64_MIN || value > INT64_MAX) {
        faber_trap("numerus overflow");
    }
    return (int64_t)value;
}

/* The store into an `int` (`int64_t`) cell: the one place the width applies.
 * `at` names the store as the runner does ("assignment to `n`"). */
static inline int64_t faber_store_i64(faber_i128 value, const char *at) {
    if (value < INT64_MIN || value > INT64_MAX) {
        char text[41];
        fprintf(stderr, "error: %s does not fit in `i64` (%s)\n", faber_i128_text(value, text), at);
        exit(EX_SOFTWARE);
    }
    return (int64_t)value;
}

/* The sized integers: a cell of `i8` ... `u64` is the plain C type, and the
 * only way into it is a store that checks the range. `faber_store_<w>` is that
 * store (the runner's `<n> does not fit in `<w>` (<at>)`); `faber_fit_<w>` is
 * the same range check where typecheck put no store node. */
#define FABER_SIZED(NAME, TYPE, MIN, MAX)                                            \
    static inline TYPE faber_store_##NAME(faber_i128 value, const char *at) {        \
        if (value < (faber_i128)(MIN) || value > (faber_i128)(MAX)) {                \
            char text[41];                                                           \
            fprintf(stderr, "error: %s does not fit in `" #NAME "` (%s)\n",          \
                    faber_i128_text(value, text), at);                               \
            exit(EX_SOFTWARE);                                                        \
        }                                                                            \
        return (TYPE)value;                                                          \
    }                                                                                \
    static inline TYPE faber_fit_##NAME(faber_i128 value) {                          \
        if (value < (faber_i128)(MIN) || value > (faber_i128)(MAX)) {                \
            faber_trap("numerus overflow");                                          \
        }                                                                            \
        return (TYPE)value;                                                          \
    }

FABER_SIZED(i8, int8_t, INT8_MIN, INT8_MAX)
FABER_SIZED(i16, int16_t, INT16_MIN, INT16_MAX)
FABER_SIZED(i32, int32_t, INT32_MIN, INT32_MAX)
FABER_SIZED(u8, uint8_t, 0, UINT8_MAX)
FABER_SIZED(u16, uint16_t, 0, UINT16_MAX)
FABER_SIZED(u32, uint32_t, 0, UINT32_MAX)
FABER_SIZED(u64, uint64_t, 0, UINT64_MAX)

/* Modular (`wrapping<W>` / `modulus<W>`) and saturating (`saturating<W>`)
 * word stores. Arithmetic is exact until the store; the wrapping store
 * reduces modulo 2^W, the saturating store clamps at the width's ends. The
 * modular reduction uses unsigned conversion (well-defined modulo 2^W) and
 * an `i128` difference into the signed range, so no conversion is
 * out of range. */
#define FABER_WRAP_UNSIGNED(NAME, TYPE)                                              \
    static inline TYPE faber_store_wrapping_##NAME(faber_i128 value) {               \
        return (TYPE)value;                                                          \
    }

#define FABER_WRAP_SIGNED(NAME, TYPE, UTYPE, HALF)                                   \
    static inline TYPE faber_store_wrapping_##NAME(faber_i128 value) {               \
        UTYPE low = (UTYPE)value;                                                    \
        return (TYPE)((faber_i128)low                                              \
                      - (low < (UTYPE)HALF ? 0 : (faber_i128)HALF * 2));            \
    }

FABER_WRAP_SIGNED(i8, int8_t, uint8_t, 128)
FABER_WRAP_SIGNED(i16, int16_t, uint16_t, 32768)
FABER_WRAP_SIGNED(i32, int32_t, uint32_t, 2147483648u)
FABER_WRAP_SIGNED(i64, int64_t, uint64_t, 9223372036854775808u)
FABER_WRAP_UNSIGNED(u8, uint8_t)
FABER_WRAP_UNSIGNED(u16, uint16_t)
FABER_WRAP_UNSIGNED(u32, uint32_t)
FABER_WRAP_UNSIGNED(u64, uint64_t)

#define FABER_SATURATE(NAME, TYPE, MIN, MAX)                                         \
    static inline TYPE faber_store_saturating_##NAME(faber_i128 value) {             \
        if (value < (faber_i128)(MIN)) {                                             \
            return (TYPE)(MIN);                                                      \
        }                                                                            \
        if (value > (faber_i128)(MAX)) {                                             \
            return (TYPE)(MAX);                                                      \
        }                                                                            \
        return (TYPE)value;                                                          \
    }

FABER_SATURATE(i8, int8_t, INT8_MIN, INT8_MAX)
FABER_SATURATE(i16, int16_t, INT16_MIN, INT16_MAX)
FABER_SATURATE(i32, int32_t, INT32_MIN, INT32_MAX)
FABER_SATURATE(i64, int64_t, INT64_MIN, INT64_MAX)
FABER_SATURATE(u8, uint8_t, 0, UINT8_MAX)
FABER_SATURATE(u16, uint16_t, 0, UINT16_MAX)
FABER_SATURATE(u32, uint32_t, 0, UINT32_MAX)
FABER_SATURATE(u64, uint64_t, 0, UINT64_MAX)

/* An optional scalar: the value and whether it is present. Text, lists and
 * genera are pointers, so their none is NULL and they need no struct. */
typedef struct faber_opt_i64 {
    bool has;
    int64_t value;
} faber_opt_i64;
typedef struct faber_opt_bool {
    bool has;
    bool value;
} faber_opt_bool;
typedef struct faber_opt_f64 {
    bool has;
    double value;
} faber_opt_f64;
/* A `wrapping<u64> ∪ none`: the payload does not fit a signed slot. */
typedef struct faber_opt_u64 {
    bool has;
    uint64_t value;
} faber_opt_u64;
