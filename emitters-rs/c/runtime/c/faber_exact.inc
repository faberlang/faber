/* ------------------------------------------------------------------------ */
/* Exact integers                                                           */
/* ------------------------------------------------------------------------ */

/* Every operand of these helpers is an `int64_t`, a literal of at most
 * `UINT64_MAX`, or a capped result, so a sum or difference of two cannot
 * overflow `faber_i128`; a product can, hence the builtin. */
static inline faber_i128 faber_cap(faber_i128 value) {
    if (value < INT64_MIN || value > (faber_i128)UINT64_MAX) {
        faber_trap("integer overflow");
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
        faber_trap("integer overflow");
    }
    return faber_cap(product);
}

/* Floor division. Operands lie in the cap, so the quotient does too (the
 * extreme is -2^63 / -1 = 2^63). */
static inline faber_i128 faber_div(faber_i128 a, faber_i128 b) {
    faber_i128 quotient;
    if (b == 0) {
        faber_trap("integer division failed");
    }
    quotient = a / b;
    if (a % b != 0 && ((a < 0) != (b < 0))) {
        quotient -= 1;
    }
    return quotient;
}

/* Floor remainder: the divisor's sign, including wide exact dividends. */
static inline faber_i128 faber_rem(faber_i128 a, faber_i128 b) {
    if (b == 0) {
        faber_trap("integer division failed");
    }
    /* Avoid both MIN / -1 and the rounded quotient's product overflowing. */
    if (a == (faber_i128)((faber_u128)1 << 127) && b == -1) {
        return 0;
    }
    faber_i128 remainder = a % b;
    if (remainder != 0 && ((a < 0) != (b < 0))) {
        remainder += b;
    }
    return remainder;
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

/* Plain consumers must never observe the modulo-2^128 ring as an exact
 * result. Trap when the signed carrier cannot represent an intermediate. */
static inline faber_i128 faber_add_exact_wide(faber_i128 a, faber_i128 b) {
    faber_i128 result;
    if (__builtin_add_overflow(a, b, &result)) faber_trap("integer overflow");
    return result;
}

static inline faber_i128 faber_sub_exact_wide(faber_i128 a, faber_i128 b) {
    faber_i128 result;
    if (__builtin_sub_overflow(a, b, &result)) faber_trap("integer overflow");
    return result;
}

static inline faber_i128 faber_mul_exact_wide(faber_i128 a, faber_i128 b) {
    faber_i128 result;
    if (__builtin_mul_overflow(a, b, &result)) faber_trap("integer overflow");
    return result;
}

static inline faber_i128 faber_div_wide(faber_i128 a, faber_i128 b) {
    faber_i128 quotient;
    if (b == 0) {
        /* A word division by zero is a modular failure, never the checked
         * numerus one: the runner's single wrapping-divisor text. */
        faber_trap("modular division failed");
    }
    if (a == (faber_i128)((faber_u128)1 << 127) && b == -1) {
        faber_trap("integer overflow");
    }
    quotient = a / b;
    if (a % b != 0 && ((a < 0) != (b < 0))) {
        quotient -= 1;
    }
    return quotient;
}

/* Plain wide bindings use the ordinary division failure, with the signed
 * carrier overflow checked before C division. */
static inline faber_i128 faber_div_exact_wide(faber_i128 a, faber_i128 b) {
    if (b == 0) faber_trap("integer division failed");
    if (a == (faber_i128)((faber_u128)1 << 127) && b == -1)
        faber_trap("integer overflow");
    faber_i128 quotient = a / b;
    if (a % b != 0 && ((a < 0) != (b < 0))) quotient -= 1;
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

static inline faber_i128 faber_shl_exact_wide(faber_i128 value, faber_i128 count) {
    if (count < 0) faber_trap("negative shift count");
    if (count >= 128) {
        if (value != 0) faber_trap("integer overflow");
        return 0;
    }
    faber_i128 result = (faber_i128)((faber_u128)value << (int)count);
    if ((result >> (int)count) != value) faber_trap("integer overflow");
    return result;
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
        faber_trap("integer overflow");
    }
    if (__builtin_mul_overflow(value, (faber_i128)1 << (int)count, &product)) {
        faber_trap("integer overflow");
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
        faber_abort("integer power failed: negative exponent");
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
        faber_trap("integer overflow");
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
            faber_trap("integer overflow");                                          \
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

/* Ranged integer stores (`policy<W, lo ‥ hi>` with inclusive ends `lo` and
 * `hi`): the range applies once, when the exact value enters the cell, before
 * the width's own store. A trapping cell fails outside the range with the
 * runner's `<v> does not fit in `<cell>` (<at>)`; a wrapping cell reduces
 * modulo the span `hi - lo + 1` (the remainder is taken non-negative, so a
 * value below `lo` folds back in); a saturating cell clamps at the ends. The
 * checker keeps a static range inside the width, so the width store that
 * follows cannot fail. An exact source may sit at either end of the `i128`
 * carrier, so the wrapping reduction counts in unsigned arithmetic and takes
 * the difference from `lo` as a sign and a magnitude: no step overflows. */
static inline faber_i128 faber_ranged_trapping(faber_i128 value, faber_i128 lo,
                                               faber_i128 hi, const char *cell,
                                               const char *at) {
    if (value < lo || value > hi) {
        char text[41];
        fprintf(stderr, "error: %s does not fit in `%s` (%s)\n", faber_i128_text(value, text),
                cell, at);
        exit(EX_SOFTWARE);
    }
    return value;
}

static inline faber_i128 faber_ranged_wrapping(faber_i128 value, faber_i128 lo, faber_i128 hi) {
    /* `hi - lo` is exact as unsigned. A span of 2^128 is the whole carrier. */
    faber_u128 span = (faber_u128)hi - (faber_u128)lo;
    faber_u128 offset;
    if (span == ~(faber_u128)0) {
        return value;
    }
    span += 1;
    /* `value - lo` as a magnitude in [0, 2^128): exact, where the signed
     * difference could pass either end of the carrier. */
    if (value >= lo) {
        offset = ((faber_u128)value - (faber_u128)lo) % span;
    } else {
        offset = span - ((faber_u128)lo - (faber_u128)value) % span;
        if (offset == span) {
            offset = 0;
        }
    }
    /* `lo + offset` lies in `[lo, hi]`, so the unsigned sum is its two's
     * complement form. */
    return (faber_i128)((faber_u128)lo + offset);
}

static inline faber_i128 faber_ranged_saturating(faber_i128 value, faber_i128 lo, faber_i128 hi) {
    if (value < lo) {
        return lo;
    }
    if (value > hi) {
        return hi;
    }
    return value;
}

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
/* A by-value stored interval `intervallum<int>`: the held bounds, the positive
 * stride, and whether the far bound is visited. The emitter owns the runtime
 * positivity of `step`; readers treat a step below one as one, matching the
 * runner's cardinality contract. */
typedef struct faber_range {
    int64_t start;
    int64_t end;
    int64_t step;
    bool inclusive;
} faber_range;
typedef struct faber_opt_range {
    bool has;
    faber_range value;
} faber_opt_range;

/* Interval algebra over the stored by-value carrier. These mirror the runner's
 * `intervallum` methods: containment follows the declared direction, stride and
 * far-bound tag; a nonpositive step reads as one for membership and counting.
 * Intersections and unions return step-one inclusive spans in the left operand's
 * direction, or absence when no member is shared or a gap separates the spans. */
static inline bool faber_range_contains(faber_range range, int64_t value) {
    bool ascending = range.start <= range.end;
    bool inside = ascending
        ? (value >= range.start && (range.inclusive ? value <= range.end : value < range.end))
        : (value <= range.start && (range.inclusive ? value >= range.end : value > range.end));
    if (!inside) {
        return false;
    }
    if (range.step <= 1) {
        return true;
    }
    /* The bounds test already put `value` on the walk side of `start`, so the
     * plain C remainder is zero exactly when the Euclidean one is. */
    return (((faber_i128)value - (faber_i128)range.start) % (faber_i128)range.step) == 0;
}

static inline int64_t faber_range_length(faber_range range) {
    faber_i128 span = range.start <= range.end
        ? (faber_i128)range.end - (faber_i128)range.start
        : (faber_i128)range.start - (faber_i128)range.end;
    if (span > INT64_MAX) {
        return INT64_MAX;
    }
    int64_t gradus = range.step > 1 ? range.step : 1;
    int64_t steps = (int64_t)span / gradus;
    int64_t remainder = (int64_t)span % gradus;
    bool one_more = range.inclusive || remainder != 0;
    if (!one_more || steps == INT64_MAX) {
        return steps;
    }
    return steps + 1;
}

/* Clamp into the interval's held member span. An exclusive far bound shrinks the
 * valid side by one in the walk direction, and an in-bounds off-step value passes
 * through unchanged, matching the runner's refinement-target conversio. */
static inline int64_t faber_range_clamp(faber_range range, int64_t value) {
    if (!range.inclusive && range.start == range.end) {
        return value;
    }
    if (faber_range_contains(range, value)) {
        return value;
    }
    bool ascending = range.start <= range.end;
    int64_t lo = ascending ? range.start : range.end;
    int64_t hi = ascending ? range.end : range.start;
    int64_t lo_valid = lo;
    int64_t hi_valid = hi;
    if (!range.inclusive) {
        if (!ascending && lo < INT64_MAX) {
            lo_valid = lo + 1;
        }
        if (ascending && hi > INT64_MIN) {
            hi_valid = hi - 1;
        }
    }
    if ((faber_i128)value < (faber_i128)lo_valid) {
        return lo_valid;
    }
    if ((faber_i128)value > (faber_i128)hi_valid) {
        return hi_valid;
    }
    return value;
}

/* Range-to-range clamp: intersection of source and target preserving source's
 * direction and target's inclusivity tag when representable; traps if the
 * intersection is empty. */
static inline faber_range faber_range_clamp_range(faber_range source, faber_range target) {
    bool a_empty = !source.inclusive && source.start == source.end;
    bool b_empty = !target.inclusive && target.start == target.end;
    if (a_empty || b_empty) {
        faber_trap("interval clamp produced an empty interval");
    }
    bool a_asc = source.start <= source.end;
    int64_t a_raw_lo = a_asc ? source.start : source.end;
    int64_t a_raw_hi = a_asc ? source.end : source.start;
    int64_t a_lo = (!source.inclusive && !a_asc) ? (a_raw_lo + 1) : a_raw_lo;
    int64_t a_hi = (!source.inclusive && a_asc) ? (a_raw_hi - 1) : a_raw_hi;

    bool b_asc = target.start <= target.end;
    int64_t b_raw_lo = b_asc ? target.start : target.end;
    int64_t b_raw_hi = b_asc ? target.end : target.start;
    int64_t b_lo = (!target.inclusive && !b_asc) ? (b_raw_lo + 1) : b_raw_lo;
    int64_t b_hi = (!target.inclusive && b_asc) ? (b_raw_hi - 1) : b_raw_hi;

    int64_t lo = a_lo > b_lo ? a_lo : b_lo;
    int64_t hi = a_hi < b_hi ? a_hi : b_hi;
    if (lo > hi) {
        faber_trap("interval clamp produced an empty interval");
    }
    if (a_asc) {
        if (!target.inclusive && hi < INT64_MAX) {
            return (faber_range){ lo, hi + 1, target.step, false };
        }
        return (faber_range){ lo, hi, target.step, true };
    }
    if (!target.inclusive && lo > INT64_MIN) {
        return (faber_range){ hi, lo - 1, target.step, false };
    }
    return (faber_range){ hi, lo, target.step, true };
}

static inline faber_opt_range faber_range_inter(faber_range a, faber_range b) {
    int64_t lo_a = a.start < a.end ? a.start : a.end;
    int64_t hi_a = a.start < a.end ? a.end : a.start;
    int64_t lo_b = b.start < b.end ? b.start : b.end;
    int64_t hi_b = b.start < b.end ? b.end : b.start;
    int64_t lo = lo_a > lo_b ? lo_a : lo_b;
    int64_t hi = hi_a < hi_b ? hi_a : hi_b;
    if ((faber_i128)lo > (faber_i128)hi) {
        return (faber_opt_range){0};
    }
    int64_t new_lo = lo;
    while (!(faber_range_contains(a, new_lo) && faber_range_contains(b, new_lo))) {
        if ((faber_i128)new_lo >= (faber_i128)hi) {
            return (faber_opt_range){0};
        }
        new_lo += 1;
    }
    int64_t new_hi = hi;
    while (!(faber_range_contains(a, new_hi) && faber_range_contains(b, new_hi))) {
        if ((faber_i128)new_hi <= (faber_i128)new_lo) {
            return (faber_opt_range){0};
        }
        new_hi -= 1;
    }
    bool left_descending = a.start > a.end;
    return (faber_opt_range){ true, (faber_range){ left_descending ? new_hi : new_lo,
                                                   left_descending ? new_lo : new_hi,
                                                   1,
                                                   true } };
}

/* Adjacency without overlap: shared endpoints that either side admits, or an
 * ascending span's low end consecutive with a descending span's high end. */
static inline bool faber_range_touches(faber_range s, faber_range o) {
    if (s.end == o.start
        && (faber_range_contains(s, o.start) || faber_range_contains(o, s.end))) {
        return true;
    }
    if (o.end == s.start
        && (faber_range_contains(o, s.start) || faber_range_contains(s, o.end))) {
        return true;
    }
    int64_t lo_s = s.start < s.end ? s.start : s.end;
    int64_t hi_s = s.start < s.end ? s.end : s.start;
    int64_t lo_o = o.start < o.end ? o.start : o.end;
    int64_t hi_o = o.start < o.end ? o.end : o.start;
    int64_t actual_hi_s = faber_range_contains(s, hi_s) || hi_s == INT64_MIN ? hi_s : hi_s - 1;
    int64_t actual_lo_o = faber_range_contains(o, lo_o) || lo_o == INT64_MAX ? lo_o : lo_o + 1;
    if ((faber_i128)actual_hi_s + 1 == (faber_i128)actual_lo_o) {
        return true;
    }
    int64_t actual_hi_o = faber_range_contains(o, hi_o) || hi_o == INT64_MIN ? hi_o : hi_o - 1;
    int64_t actual_lo_s = faber_range_contains(s, lo_s) || lo_s == INT64_MAX ? lo_s : lo_s + 1;
    return (faber_i128)actual_hi_o + 1 == (faber_i128)actual_lo_s;
}

static inline faber_opt_range faber_range_union(faber_range a, faber_range b) {
    if (!faber_range_inter(a, b).has && !faber_range_touches(a, b)) {
        return (faber_opt_range){0};
    }
    int64_t lo_a = a.start < a.end ? a.start : a.end;
    int64_t hi_a = a.start < a.end ? a.end : a.start;
    int64_t lo_b = b.start < b.end ? b.start : b.end;
    int64_t hi_b = b.start < b.end ? b.end : b.start;
    int64_t lo = lo_a < lo_b ? lo_a : lo_b;
    int64_t hi = hi_a > hi_b ? hi_a : hi_b;
    int64_t new_lo = lo;
    while (!(faber_range_contains(a, new_lo) || faber_range_contains(b, new_lo))) {
        if ((faber_i128)new_lo >= (faber_i128)hi) {
            return (faber_opt_range){0};
        }
        new_lo += 1;
    }
    int64_t new_hi = hi;
    while (!(faber_range_contains(a, new_hi) || faber_range_contains(b, new_hi))) {
        if ((faber_i128)new_hi <= (faber_i128)new_lo) {
            return (faber_opt_range){0};
        }
        new_hi -= 1;
    }
    bool left_descending = a.start > a.end;
    return (faber_opt_range){ true, (faber_range){ left_descending ? new_hi : new_lo,
                                                   left_descending ? new_lo : new_hi,
                                                   1,
                                                   true } };
}

static inline bool faber_range_closed_bounds(faber_range r, int64_t *lo, int64_t *hi) {
    if (!r.inclusive && r.start == r.end) {
        return false;
    }
    if (r.start <= r.end) {
        *lo = r.start;
        *hi = r.inclusive ? r.end : (r.end - 1);
    } else {
        *lo = r.inclusive ? r.end : (r.end + 1);
        *hi = r.start;
    }
    return true;
}

static inline bool faber_range_relation(faber_range inner, faber_range outer, bool strict) {
    int64_t i_lo = 0, i_hi = 0, o_lo = 0, o_hi = 0;
    bool i_ok = faber_range_closed_bounds(inner, &i_lo, &i_hi);
    bool o_ok = faber_range_closed_bounds(outer, &o_lo, &o_hi);
    if (!i_ok && !o_ok) {
        return !strict;
    }
    if (!i_ok) {
        return true;
    }
    if (!o_ok) {
        return false;
    }
    return o_lo <= i_lo && i_hi <= o_hi && (!strict || o_lo < i_lo || i_hi < o_hi);
}

static inline bool faber_range_subseteq(faber_range a, faber_range b) {
    return faber_range_relation(a, b, false);
}

static inline bool faber_range_subset(faber_range a, faber_range b) {
    return faber_range_relation(a, b, true);
}

static inline bool faber_range_supseteq(faber_range a, faber_range b) {
    return faber_range_relation(b, a, false);
}

static inline bool faber_range_supset(faber_range a, faber_range b) {
    return faber_range_relation(b, a, true);
}
