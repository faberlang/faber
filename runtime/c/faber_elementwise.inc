/* ------------------------------------------------------------------------ */
/* Elementwise list operators                                               */
/* ------------------------------------------------------------------------ */

/* The aggregate-operator rulings lift `+ - * /` and the per-element
 * comparisons over a list (scalar broadcast on either side), pairing two
 * lists by position and requiring equal lengths. The runner's element
 * arithmetic is exact until the element store, so the integer pairs go
 * through the exact helpers and `faber_store_i64`. Mirrors the MIR runner's
 * `array_lift` / `array_elementwise`. */

#define FABER_LIST_GT_SCALAR(a, b) ((a) > (b))
#define FABER_LIST_LE_SCALAR(a, b) ((a) <= (b))
#define FABER_LIST_GE_SCALAR(a, b) ((a) >= (b))
#define FABER_LIST_NE_SCALAR(a, b) ((a) != (b))
#define FABER_LIST_GT_F64(a, b) (faber_f64_total_key(a) > faber_f64_total_key(b))
#define FABER_LIST_LE_F64(a, b) (faber_f64_total_key(a) <= faber_f64_total_key(b))
#define FABER_LIST_GE_F64(a, b) (faber_f64_total_key(a) >= faber_f64_total_key(b))
#define FABER_LIST_EQ_F64(a, b) ((a) == (b))
#define FABER_LIST_NE_F64(a, b) ((a) != (b))
#define FABER_LIST_GT_F32(a, b) (faber_f32_total_key(a) > faber_f32_total_key(b))
#define FABER_LIST_LE_F32(a, b) (faber_f32_total_key(a) <= faber_f32_total_key(b))
#define FABER_LIST_GE_F32(a, b) (faber_f32_total_key(a) >= faber_f32_total_key(b))
#define FABER_LIST_EQ_F32(a, b) ((a) == (b))
#define FABER_LIST_NE_F32(a, b) ((a) != (b))

static inline int64_t faber_i64_lift_add(int64_t x, int64_t y) {
    return faber_store_i64(faber_add(x, y), "element");
}

static inline int64_t faber_i64_lift_sub(int64_t x, int64_t y) {
    return faber_store_i64(faber_sub(x, y), "element");
}

static inline int64_t faber_i64_lift_mul(int64_t x, int64_t y) {
    return faber_store_i64(faber_mul(x, y), "element");
}

static inline int64_t faber_i64_lift_div(int64_t x, int64_t y) {
    return faber_store_i64(faber_div(x, y), "element");
}

static inline double faber_f64_lift_add(double x, double y) { return x + y; }
static inline double faber_f64_lift_sub(double x, double y) { return x - y; }
static inline double faber_f64_lift_mul(double x, double y) { return x * y; }
static inline double faber_f64_lift_div(double x, double y) { return x / y; }
static inline float faber_f32_lift_add(float x, float y) { return x + y; }
static inline float faber_f32_lift_sub(float x, float y) { return x - y; }
static inline float faber_f32_lift_mul(float x, float y) { return x * y; }
static inline float faber_f32_lift_div(float x, float y) { return x / y; }

/* One lift family: `_pair` over two equal-length lists, `_left` and `_right`
 * for a scalar on the right or left. `OP` is the element operation; `LABEL`
 * is the runner's operation label, so a length mismatch traps with the same
 * message the MIR runner reports (behavior cases pin that text). */
#define FABER_LIST_LIFT(FN, INTYPE, INLIST, OUTTYPE, OUTLIST, OP, LABEL)                 \
    static inline OUTLIST *faber_list_##FN##_lift_pair(faber_arena *arena,               \
                                                       const INLIST *a,                  \
                                                       const INLIST *b) {                \
        int64_t at;                                                                      \
        OUTLIST *out;                                                                    \
        if (a->len != b->len) {                                                          \
            faber_trap(LABEL " length mismatch");                                        \
        }                                                                                \
        out = OUTLIST##_new(arena, a->len);                                              \
        for (at = 0; at < a->len; at++) {                                                \
            out->items[at] = (OUTTYPE)OP(a->items[at], b->items[at]);                    \
        }                                                                                \
        out->len = a->len;                                                               \
        return out;                                                                      \
    }                                                                                    \
                                                                                         \
    static inline OUTLIST *faber_list_##FN##_lift_left(faber_arena *arena,               \
                                                       const INLIST *a, INTYPE y) {      \
        int64_t at;                                                                      \
        OUTLIST *out = OUTLIST##_new(arena, a->len);                                     \
        for (at = 0; at < a->len; at++) {                                                \
            out->items[at] = (OUTTYPE)OP(a->items[at], y);                               \
        }                                                                                \
        out->len = a->len;                                                               \
        return out;                                                                      \
    }                                                                                    \
                                                                                         \
    static inline OUTLIST *faber_list_##FN##_lift_right(faber_arena *arena,              \
                                                        INTYPE x, const INLIST *a) {     \
        int64_t at;                                                                      \
        OUTLIST *out = OUTLIST##_new(arena, a->len);                                     \
        for (at = 0; at < a->len; at++) {                                                \
            out->items[at] = (OUTTYPE)OP(x, a->items[at]);                               \
        }                                                                                \
        out->len = a->len;                                                               \
        return out;                                                                      \
    }

FABER_LIST_LIFT(i64_add, int64_t, faber_list_i64, int64_t, faber_list_i64, faber_i64_lift_add, "lista add")
FABER_LIST_LIFT(i64_sub, int64_t, faber_list_i64, int64_t, faber_list_i64, faber_i64_lift_sub, "lista sub")
FABER_LIST_LIFT(i64_mul, int64_t, faber_list_i64, int64_t, faber_list_i64, faber_i64_lift_mul, "lista mul")
FABER_LIST_LIFT(i64_div, int64_t, faber_list_i64, int64_t, faber_list_i64, faber_i64_lift_div, "lista div")
FABER_LIST_LIFT(f64_add, double, faber_list_f64, double, faber_list_f64, faber_f64_lift_add, "lista add")
FABER_LIST_LIFT(f64_sub, double, faber_list_f64, double, faber_list_f64, faber_f64_lift_sub, "lista sub")
FABER_LIST_LIFT(f64_mul, double, faber_list_f64, double, faber_list_f64, faber_f64_lift_mul, "lista mul")
FABER_LIST_LIFT(f64_div, double, faber_list_f64, double, faber_list_f64, faber_f64_lift_div, "lista div")
FABER_LIST_LIFT(f32_add, float, faber_list_f32, float, faber_list_f32, faber_f32_lift_add, "lista add")
FABER_LIST_LIFT(f32_sub, float, faber_list_f32, float, faber_list_f32, faber_f32_lift_sub, "lista sub")
FABER_LIST_LIFT(f32_mul, float, faber_list_f32, float, faber_list_f32, faber_f32_lift_mul, "lista mul")
FABER_LIST_LIFT(f32_div, float, faber_list_f32, float, faber_list_f32, faber_f32_lift_div, "lista div")

FABER_LIST_LIFT(i64_lt, int64_t, faber_list_i64, bool, faber_list_bool, FABER_LIST_LT_SCALAR, "lista lt")
FABER_LIST_LIFT(i64_gt, int64_t, faber_list_i64, bool, faber_list_bool, FABER_LIST_GT_SCALAR, "lista gt")
FABER_LIST_LIFT(i64_le, int64_t, faber_list_i64, bool, faber_list_bool, FABER_LIST_LE_SCALAR, "lista lt-eq")
FABER_LIST_LIFT(i64_ge, int64_t, faber_list_i64, bool, faber_list_bool, FABER_LIST_GE_SCALAR, "lista gt-eq")
FABER_LIST_LIFT(i64_eq, int64_t, faber_list_i64, bool, faber_list_bool, FABER_LIST_EQ_SCALAR, "lista value-eq")
FABER_LIST_LIFT(i64_ne, int64_t, faber_list_i64, bool, faber_list_bool, FABER_LIST_NE_SCALAR, "lista value-not-eq")
FABER_LIST_LIFT(f64_lt, double, faber_list_f64, bool, faber_list_bool, FABER_LIST_LT_F64, "lista lt")
FABER_LIST_LIFT(f64_gt, double, faber_list_f64, bool, faber_list_bool, FABER_LIST_GT_F64, "lista gt")
FABER_LIST_LIFT(f64_le, double, faber_list_f64, bool, faber_list_bool, FABER_LIST_LE_F64, "lista lt-eq")
FABER_LIST_LIFT(f64_ge, double, faber_list_f64, bool, faber_list_bool, FABER_LIST_GE_F64, "lista gt-eq")
FABER_LIST_LIFT(f64_eq, double, faber_list_f64, bool, faber_list_bool, FABER_LIST_EQ_F64, "lista value-eq")
FABER_LIST_LIFT(f64_ne, double, faber_list_f64, bool, faber_list_bool, FABER_LIST_NE_F64, "lista value-not-eq")
FABER_LIST_LIFT(f32_lt, float, faber_list_f32, bool, faber_list_bool, FABER_LIST_LT_F32, "lista lt")
FABER_LIST_LIFT(f32_gt, float, faber_list_f32, bool, faber_list_bool, FABER_LIST_GT_F32, "lista gt")
FABER_LIST_LIFT(f32_le, float, faber_list_f32, bool, faber_list_bool, FABER_LIST_LE_F32, "lista lt-eq")
FABER_LIST_LIFT(f32_ge, float, faber_list_f32, bool, faber_list_bool, FABER_LIST_GE_F32, "lista gt-eq")
FABER_LIST_LIFT(f32_eq, float, faber_list_f32, bool, faber_list_bool, FABER_LIST_EQ_F32, "lista value-eq")
FABER_LIST_LIFT(f32_ne, float, faber_list_f32, bool, faber_list_bool, FABER_LIST_NE_F32, "lista value-not-eq")

/* Whole-list equality (`≡` / `≢`): a length check then per-element equality,
 * one `bool` (the lifted comparisons are the ones with a list result). */
#define FABER_LIST_EQUAL(FN, ELEM, EQ)                                                    \
    static inline bool faber_list_##FN##_equal(const faber_list_##FN *a,                  \
                                                const faber_list_##FN *b) {               \
        int64_t at;                                                                      \
        if (a->len != b->len) {                                                          \
            return false;                                                                \
        }                                                                                \
        for (at = 0; at < a->len; at++) {                                                \
            if (!(EQ(a->items[at], b->items[at]))) {                                     \
                return false;                                                            \
            }                                                                            \
        }                                                                                \
        return true;                                                                     \
    }

FABER_LIST_EQUAL(i64, int64_t, FABER_LIST_EQ_SCALAR)
FABER_LIST_EQUAL(text, faber_text, FABER_LIST_EQ_TEXT)
FABER_LIST_EQUAL(bool, bool, FABER_LIST_EQ_SCALAR)
FABER_LIST_EQUAL(f64, double, FABER_LIST_EQ_F64)
FABER_LIST_EQUAL(f32, float, FABER_LIST_EQ_F32)
FABER_LIST_EQUAL(b8, uint8_t, FABER_LIST_EQ_SCALAR)
FABER_LIST_EQUAL(b16, uint16_t, FABER_LIST_EQ_SCALAR)
FABER_LIST_EQUAL(b32, uint32_t, FABER_LIST_EQ_SCALAR)
FABER_LIST_EQUAL(b64, uint64_t, FABER_LIST_EQ_SCALAR)

/* Integer lists: the exact sum, and the first index of the extreme. */
static inline faber_i128 faber_list_i64_sum(const faber_list_i64 *list) {
    faber_i128 total = 0;
    int64_t at;
    for (at = 0; at < list->len; at++) {
        total = faber_add(total, list->items[at]);
    }
    return total;
}

/* A sized-integer list (`list<i8>` … `list<u64>`) sums exactly like `int`:
 * the accumulation is unbounded and the declared width applies only where
 * the total is stored. */
#define FABER_LIST_SIZED_SUM(NAME, TYPE)                                                \
    static inline faber_i128 faber_list_##NAME##_sum(const faber_list_##NAME *list) {  \
        faber_i128 total = 0;                                                           \
        int64_t at;                                                                     \
        for (at = 0; at < list->len; at++) {                                            \
            total = faber_add(total, (faber_i128)list->items[at]);                      \
        }                                                                               \
        return total;                                                                   \
    }

FABER_LIST_SIZED_SUM(i8, int8_t)
FABER_LIST_SIZED_SUM(i16, int16_t)
FABER_LIST_SIZED_SUM(i32, int32_t)
FABER_LIST_SIZED_SUM(u8, uint8_t)
FABER_LIST_SIZED_SUM(u16, uint16_t)
FABER_LIST_SIZED_SUM(u32, uint32_t)
FABER_LIST_SIZED_SUM(u64, uint64_t)
#undef FABER_LIST_SIZED_SUM

/* Float sums retain every binary64 significand in units of 2^-1074, then round
 * once to nearest/ties-even like the MIR runner. Each exponent bin is an i128:
 * even INT64_MAX contributions of 53 bits fit below 2^116. The two unsigned
 * magnitudes below cover the full binary64 exponent range plus list length. */
#define FABER_F64_SUM_BIN_COUNT 2046
#define FABER_F64_SUM_LIMB_COUNT 34

typedef struct faber_f64_sum {
    faber_i128 bins[FABER_F64_SUM_BIN_COUNT];
    bool saw_nan;
    bool saw_positive_infinity;
    bool saw_negative_infinity;
} faber_f64_sum;

static inline void faber_f64_sum_add_limb(uint64_t *limbs, size_t at, uint64_t value) {
    while (value != 0 && at < FABER_F64_SUM_LIMB_COUNT) {
        uint64_t previous = limbs[at];
        limbs[at] = previous + value;
        value = limbs[at] < previous;
        at++;
    }
}

static inline void faber_f64_sum_add_magnitude(uint64_t *limbs, unsigned shift,
                                               faber_u128 magnitude) {
    size_t word = (size_t)(shift / 64);
    unsigned bits = shift % 64;
    uint64_t low = (uint64_t)magnitude;
    uint64_t high = (uint64_t)(magnitude >> 64);
    if (bits == 0) {
        faber_f64_sum_add_limb(limbs, word, low);
        faber_f64_sum_add_limb(limbs, word + 1, high);
    } else {
        faber_f64_sum_add_limb(limbs, word, low << bits);
        faber_f64_sum_add_limb(limbs, word + 1,
                               (low >> (64 - bits)) | (high << bits));
        faber_f64_sum_add_limb(limbs, word + 2, high >> (64 - bits));
    }
}

static inline bool faber_f64_sum_bit(const uint64_t *limbs, size_t bit) {
    return ((limbs[bit / 64] >> (bit % 64)) & UINT64_C(1)) != 0;
}

/* Test whether any of the `limit` least-significant bits are set. */
static inline bool faber_f64_sum_any_below(const uint64_t *limbs, size_t limit) {
    size_t whole = limit / 64;
    unsigned remainder = (unsigned)(limit % 64);
    size_t at;
    for (at = 0; at < whole; at++) {
        if (limbs[at] != 0) {
            return true;
        }
    }
    return remainder != 0 &&
           (limbs[whole] & ((UINT64_C(1) << remainder) - UINT64_C(1))) != 0;
}

static inline double faber_f64_sum_total(const faber_f64_sum *sum) {
    uint64_t positive[FABER_F64_SUM_LIMB_COUNT] = {0};
    uint64_t negative[FABER_F64_SUM_LIMB_COUNT] = {0};
    uint64_t magnitude[FABER_F64_SUM_LIMB_COUNT] = {0};
    const uint64_t fraction_mask = (UINT64_C(1) << 52) - UINT64_C(1);
    const uint64_t carry_bit = UINT64_C(1) << 53;
    bool is_negative = false;
    size_t at;

    if (sum->saw_nan || (sum->saw_positive_infinity && sum->saw_negative_infinity)) {
        return NAN;
    }
    if (sum->saw_positive_infinity) {
        return INFINITY;
    }
    if (sum->saw_negative_infinity) {
        return -INFINITY;
    }
    for (at = 0; at < FABER_F64_SUM_BIN_COUNT; at++) {
        faber_i128 coefficient = sum->bins[at];
        if (coefficient > 0) {
            faber_f64_sum_add_magnitude(positive, (unsigned)at, (faber_u128)coefficient);
        } else if (coefficient < 0) {
            faber_f64_sum_add_magnitude(negative, (unsigned)at,
                                        (faber_u128)(-(faber_u128)coefficient));
        }
    }

    /* Subtract the smaller unsigned magnitude from the larger. */
    for (at = FABER_F64_SUM_LIMB_COUNT; at > 0; at--) {
        size_t limb = at - 1;
        if (positive[limb] != negative[limb]) {
            is_negative = positive[limb] < negative[limb];
            break;
        }
    }
    {
        const uint64_t *larger = is_negative ? negative : positive;
        const uint64_t *smaller = is_negative ? positive : negative;
        uint64_t borrow = 0;
        for (at = 0; at < FABER_F64_SUM_LIMB_COUNT; at++) {
            uint64_t left = larger[at];
            uint64_t right = smaller[at];
            magnitude[at] = left - right - borrow;
            borrow = (uint64_t)(left < right || (borrow != 0 && left == right));
        }
    }

    /* Locate the leading bit. Exact zero, including cancellation, is positive zero. */
    for (at = FABER_F64_SUM_LIMB_COUNT; at > 0 && magnitude[at - 1] == 0; at--) {
    }
    if (at == 0) {
        return 0.0;
    }
    {
        uint64_t leading = magnitude[at - 1];
        unsigned leading_bits = 0;
        size_t bit_length;
        uint64_t result_bits = is_negative ? (UINT64_C(1) << 63) : 0;
        while (leading != 0) {
            leading >>= 1;
            leading_bits++;
        }
        bit_length = (at - 1) * 64 + leading_bits;
        if (bit_length <= 52) {
            result_bits |= magnitude[0];
        } else {
            size_t shift = bit_length - 53;
            uint64_t significand = 0;
            uint64_t exponent;
            int bit;
            for (bit = 52; bit >= 0; bit--) {
                significand = (significand << 1) |
                              (uint64_t)faber_f64_sum_bit(magnitude, shift + (size_t)bit);
            }
            if (shift != 0 && faber_f64_sum_bit(magnitude, shift - 1) &&
                (faber_f64_sum_any_below(magnitude, shift - 1) || (significand & 1) != 0)) {
                significand++;
            }
            if (significand == carry_bit) {
                significand >>= 1;
                shift++;
            }
            exponent = (uint64_t)shift + UINT64_C(1);
            if (exponent >= UINT64_C(0x7ff)) {
                result_bits |= UINT64_C(0x7ff) << 52;
            } else {
                result_bits |= (exponent << 52) | (significand & fraction_mask);
            }
        }
        {
            double result;
            memcpy(&result, &result_bits, sizeof result);
            return result;
        }
    }
}

static inline void faber_f64_sum_add(faber_f64_sum *sum, double value) {
    uint64_t bits;
    uint64_t exponent;
    uint64_t fraction;
    uint64_t significand;
    unsigned shift;
    faber_i128 signed_significand;
    memcpy(&bits, &value, sizeof bits);
    exponent = (bits >> 52) & UINT64_C(0x7ff);
    fraction = bits & ((UINT64_C(1) << 52) - UINT64_C(1));
    if (exponent == UINT64_C(0x7ff)) {
        if (fraction != 0) {
            sum->saw_nan = true;
        } else if ((bits >> 63) == 0) {
            sum->saw_positive_infinity = true;
        } else {
            sum->saw_negative_infinity = true;
        }
        return;
    }
    if (exponent == 0) {
        shift = 0;
        significand = fraction;
    } else {
        shift = (unsigned)exponent - 1;
        significand = (UINT64_C(1) << 52) | fraction;
    }
    if (significand == 0) {
        return;
    }
    signed_significand = (faber_i128)significand;
    if ((bits >> 63) != 0) {
        signed_significand = -signed_significand;
    }
    sum->bins[shift] += signed_significand;
}

static inline double faber_list_f64_sum(const faber_list_f64 *list) {
    faber_f64_sum sum = {0};
    int64_t at;
    for (at = 0; at < list->len; at++) {
        faber_f64_sum_add(&sum, list->items[at]);
    }
    return faber_f64_sum_total(&sum);
}

static inline double faber_list_f32_sum(const faber_list_f32 *list) {
    faber_f64_sum sum = {0};
    int64_t at;
    for (at = 0; at < list->len; at++) {
        faber_f64_sum_add(&sum, (double)list->items[at]);
    }
    return faber_f64_sum_total(&sum);
}

#undef FABER_F64_SUM_BIN_COUNT
#undef FABER_F64_SUM_LIMB_COUNT

static inline bool faber_list_i64_argmax(const faber_list_i64 *list, int64_t *out) {
    int64_t at;
    if (list->len == 0) {
        return false;
    }
    *out = 0;
    for (at = 1; at < list->len; at++) {
        if (list->items[at] > list->items[*out]) {
            *out = at;
        }
    }
    return true;
}

static inline bool faber_list_i64_argmin(const faber_list_i64 *list, int64_t *out) {
    int64_t at;
    if (list->len == 0) {
        return false;
    }
    *out = 0;
    for (at = 1; at < list->len; at++) {
        if (list->items[at] < list->items[*out]) {
            *out = at;
        }
    }
    return true;
}
