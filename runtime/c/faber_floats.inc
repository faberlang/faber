/* ------------------------------------------------------------------------ */
/* Floats                                                                   */
/* ------------------------------------------------------------------------ */

/* `a ÷ b` on integers: both convert to binary64 (round to nearest, the
 * runner's rule), and a zero divisor traps like integer division. */
static inline double faber_true_div(faber_i128 a, faber_i128 b) {
    if (b == 0) {
        faber_trap("numerus division failed");
    }
    return (double)a / (double)b;
}

/* Floor remainder on floats: the divisor's sign, and a zero result takes the
 * divisor's sign too (the runner's and the Rust runtime's rule). */
static inline double faber_fmod_f64(double a, double b) {
    double remainder = fmod(a, b);
    if (remainder == 0.0) {
        return b < 0.0 ? -0.0 : 0.0;
    }
    if ((remainder < 0.0) != (b < 0.0)) {
        return remainder + b;
    }
    return remainder;
}

/* A rounded float as an `int`: the runner saturates at the int64 range and
 * maps NaN to 0, where a plain C cast would be undefined behavior. */
static inline int64_t faber_saturate_i64(double value) {
    if (value != value) {
        return 0;
    }
    if (value >= 9223372036854775808.0) {
        return INT64_MAX;
    }
    if (value < -9223372036854775808.0) {
        return INT64_MIN;
    }
    return (int64_t)value;
}

/* `⌊x⌋`, `⌈x⌉`, and `⌊x⌉` (nearest, ties to the even neighbour: `rint` in the
 * default rounding mode, never `round`, which ties away from zero). */
static inline int64_t faber_floor_i64(double value) {
    return faber_saturate_i64(floor(value));
}

static inline int64_t faber_ceil_i64(double value) {
    return faber_saturate_i64(ceil(value));
}

static inline int64_t faber_nearest_i64(double value) {
    return faber_saturate_i64(rint(value));
}

/* `⌊x⌋` toward zero. */
static inline int64_t faber_trunc_i64(double value) {
    return faber_saturate_i64(trunc(value));
}

/* `|x|`, `signum`: the runner is `f64::abs` / `f64::signum`. Rust's `signum`
 * maps `+0.0` to `1.0`, `-0.0` to `-1.0`, and propagates NaN. */
static inline double faber_abs_f64(double value) {
    return fabs(value);
}

static inline double faber_signum_f64(double value) {
    if (isnan(value)) {
        return value;
    }
    return signbit(value) ? -1.0 : 1.0;
}

/* IEEE 754-2019 `minimum` / `maximum`: NaN in either operand propagates, and
 * `-0.0` orders below `+0.0` (`ieee_minimum` / `ieee_maximum` in the runner). */
static inline double faber_minimum_f64(double a, double b) {
    if (isnan(a) || isnan(b)) {
        return a + b;
    }
    if (a < b || (a == b && signbit(a))) {
        return a;
    }
    return b;
}

static inline double faber_maximum_f64(double a, double b) {
    if (isnan(a) || isnan(b)) {
        return a + b;
    }
    if (a > b || (a == b && !signbit(a))) {
        return a;
    }
    return b;
}

/* `≈` / `≉` between floats: `|a − b| <= 1e-9 · max(|a|, |b|)` (`approx_f64`). */
static inline bool faber_approx_f64(double a, double b) {
    double difference = a - b;
    double scale = a < 0 ? -a : a;
    double other = b < 0 ? -b : b;
    if (difference < 0) {
        difference = -difference;
    }
    if (other > scale) {
        scale = other;
    }
    return difference <= 1e-9 * scale;
}

/* `fractus.potentia(n)`: IEEE 754 `pow` with no domain guard (`f64::powf`,
 * which the runner uses). */
static inline double faber_pow_f64(double base, double exponent) {
    return pow(base, exponent);
}

/* The binary32 siblings. A `float` operation on two `float` operands already
 * rounds per operation (the runner's declared-width rule), so the plain C
 * operators are the arithmetic; only what C would get wrong is a helper: the
 * floored `%`, the float-valued methods and the tolerance equality. */
static inline float faber_fmod_f32(float a, float b) {
    float remainder = fmodf(a, b);
    if (remainder == 0.0f) {
        return b < 0.0f ? -0.0f : 0.0f;
    }
    if ((remainder < 0.0f) != (b < 0.0f)) {
        return remainder + b;
    }
    return remainder;
}

static inline float faber_abs_f32(float value) {
    return fabsf(value);
}

static inline float faber_signum_f32(float value) {
    if (isnan(value)) {
        return value;
    }
    return signbit(value) ? -1.0f : 1.0f;
}

static inline float faber_minimum_f32(float a, float b) {
    if (isnan(a) || isnan(b)) {
        return a + b;
    }
    if (a < b || (a == b && signbit(a))) {
        return a;
    }
    return b;
}

static inline float faber_maximum_f32(float a, float b) {
    if (isnan(a) || isnan(b)) {
        return a + b;
    }
    if (a > b || (a == b && !signbit(a))) {
        return a;
    }
    return b;
}

static inline bool faber_approx_f32(float a, float b) {
    float difference = a - b;
    float scale = a < 0 ? -a : a;
    float other = b < 0 ? -b : b;
    if (difference < 0) {
        difference = -difference;
    }
    if (other > scale) {
        scale = other;
    }
    return difference <= 1e-9f * scale;
}

static inline float faber_pow_f32(float base, float exponent) {
    return powf(base, exponent);
}

/* An exact comparison of an integer with a float by their true values:
 * -1 (less), 0 (equal), 1 (greater), 2 (unordered: NaN). A C comparison would
 * round the integer to binary64 first. Mirrors `faber::exact::cmp_int_float`. */
static inline int faber_cmp_int_float(faber_i128 integer, double value) {
    const double limit = 170141183460469231731687303715884105728.0;
    faber_i128 whole;
    double fraction;
    if (value != value) {
        return 2;
    }
    if (value >= limit) {
        return -1;
    }
    if (value <= -limit) {
        return 1;
    }
    whole = (faber_i128)value;
    if (integer != whole) {
        return integer < whole ? -1 : 1;
    }
    fraction = value - (double)whole;
    return fraction > 0.0 ? -1 : fraction < 0.0 ? 1 : 0;
}

/* `≅` / `≇` of an integer and a float, by true value (`cmp_int_float == 0`). */
static inline bool faber_int_eq_float(faber_i128 integer, double value) {
    return faber_cmp_int_float(integer, value) == 0;
}

static inline bool faber_int_lt_float(faber_i128 a, double b) {
    return faber_cmp_int_float(a, b) == -1;
}

static inline bool faber_int_le_float(faber_i128 a, double b) {
    int order = faber_cmp_int_float(a, b);
    return order == -1 || order == 0;
}

static inline bool faber_int_gt_float(faber_i128 a, double b) {
    return faber_cmp_int_float(a, b) == 1;
}

static inline bool faber_int_ge_float(faber_i128 a, double b) {
    int order = faber_cmp_int_float(a, b);
    return order == 1 || order == 0;
}

/* The text of a float, as the runner prints it (`display_float_at_width`):
 * an integral value prints its exact decimal expansion and `.0`
 * (`123456789012345683968.0`, `-0.0`); any other finite value prints its
 * shortest round-trip digits positionally, never in exponent form
 * (`0.30000000000000004`, `0.0000001`); the specials are `inf`, `-inf`,
 * `NaN`. Writes into `buffer`, which holds FABER_F64_TEXT bytes.
 *
 * The shortest digits come from the least precision that `strtod` reads back
 * as the same value. Round-tripping is monotone in the precision — a p-digit
 * decimal that reads back as the value keeps reading back at any finer
 * precision, because every p-digit decimal is also a q-digit one (q > p), so
 * the closest q-digit decimal is at least as close to the value as the
 * closest p-digit one — and a gallop over 1, 2, 4, 8, 16 with a bisection
 * between the last failure and the first success settles that precision in
 * at most 8 `snprintf`+`strtod` pairs instead of 17. With a correctly
 * rounding C library (glibc, musl, Apple) that is the shortest
 * representation, and the closest one at that length, which is what the
 * runner's Rust formatting picks. */
#define FABER_F64_TEXT 400

static inline const char *faber_f64_text(double value, char *buffer) {
    char scientific[32];
    char digits[20];
    size_t count = 0;
    int exponent;
    size_t at = 0;
    const char *cursor;
    if (value != value) {
        return "NaN";
    }
    if (value > DBL_MAX) {
        return "inf";
    }
    if (value < -DBL_MAX) {
        return "-inf";
    }
    /* Every binary64 at or beyond 2^52 in magnitude is integral. */
    if ((value < 0.0 ? -value : value) >= 4503599627370496.0 || value == (double)(int64_t)value) {
        snprintf(buffer, FABER_F64_TEXT, "%.1f", value);
        return buffer;
    }
    /* Gallop the precision up while the value fails to read back, then
     * bisect between the last failure and the first success; `scientific`
     * holds the settled digits whenever the last probe was the success, and
     * the answer of 17 can end on a failure, so only that case reformats. */
    int low = 0;
    int high = 18;
    int probe = 1;
    for (;;) {
        snprintf(scientific, sizeof scientific, "%.*e", probe - 1, value);
        if (strtod(scientific, NULL) == value) {
            high = probe;
        } else {
            low = probe;
        }
        if (high - low <= 1) {
            break;
        }
        probe = high == 18 ? probe * 2 : (low + high) / 2;
        if (probe > 17) {
            probe = 17;
        }
    }
    if (high != probe) {
        snprintf(scientific, sizeof scientific, "%.*e", high - 1, value);
    }
    /* `scientific` is [-]d[.ddd]e(+|-)xx: collect the digits and exponent. */
    cursor = scientific;
    if (*cursor == '-') {
        buffer[at++] = '-';
        cursor++;
    }
    for (; *cursor != 'e'; cursor++) {
        if (*cursor != '.') {
            digits[count++] = *cursor;
        }
    }
    exponent = atoi(cursor + 1);
    /* A non-integral value has fraction digits, so the point falls inside or
     * before the digits: `exponent < count - 1`. */
    if (exponent >= 0) {
        memcpy(buffer + at, digits, (size_t)exponent + 1);
        at += (size_t)exponent + 1;
        buffer[at++] = '.';
        memcpy(buffer + at, digits + exponent + 1, count - (size_t)exponent - 1);
        at += count - (size_t)exponent - 1;
    } else {
        int zeros;
        buffer[at++] = '0';
        buffer[at++] = '.';
        for (zeros = 0; zeros < -exponent - 1; zeros++) {
            buffer[at++] = '0';
        }
        memcpy(buffer + at, digits, count);
        at += count;
    }
    buffer[at] = '\0';
    return buffer;
}

/* The text of a binary32, as `print` of a declared `f32` writes it (the
 * runner's `display_float_at_width`): the shortest round-trip digits for the
 * binary32 width, positionally never in exponent form, with `.0` on an
 * integral value (`16777216.0`, `0.30000001`); the specials are `inf`,
 * `-inf`, `NaN`. Writes into `buffer`, which holds FABER_F32_TEXT bytes. */
#define FABER_F32_TEXT 64

static inline const char *faber_f32_text(float value, char *buffer) {
    char scientific[32];
    char digits[20];
    size_t count = 0;
    int exponent;
    int precision;
    size_t at = 0;
    const char *cursor;
    if (value != value) {
        return "NaN";
    }
    if (value > FLT_MAX) {
        return "inf";
    }
    if (value < -FLT_MAX) {
        return "-inf";
    }
    /* The shortest `%.*e` that `strtof` reads back as the same float; nine
     * significant digits always suffice for binary32. */
    for (precision = 1; precision <= 9; precision++) {
        snprintf(scientific, sizeof scientific, "%.*e", precision - 1, (double)value);
        if (strtof(scientific, NULL) == value) {
            break;
        }
    }
    cursor = scientific;
    if (*cursor == '-') {
        buffer[at++] = '-';
        cursor++;
    }
    for (; *cursor != 'e'; cursor++) {
        if (*cursor != '.') {
            digits[count++] = *cursor;
        }
    }
    exponent = atoi(cursor + 1);
    /* The point falls at or past the last digit for an integral value: the
     * digits, the trailing zeros, then `.0` (never the exact binary
     * expansion a `%.1f` would write). */
    if (exponent >= (int)count - 1) {
        int zeros;
        memcpy(buffer + at, digits, count);
        at += count;
        for (zeros = 0; zeros < exponent - (int)count + 1; zeros++) {
            buffer[at++] = '0';
        }
        buffer[at++] = '.';
        buffer[at++] = '0';
    } else if (exponent >= 0) {
        memcpy(buffer + at, digits, (size_t)exponent + 1);
        at += (size_t)exponent + 1;
        buffer[at++] = '.';
        memcpy(buffer + at, digits + exponent + 1, count - (size_t)exponent - 1);
        at += count - (size_t)exponent - 1;
    } else {
        int zeros;
        buffer[at++] = '0';
        buffer[at++] = '.';
        for (zeros = 0; zeros < -exponent - 1; zeros++) {
            buffer[at++] = '0';
        }
        memcpy(buffer + at, digits, count);
        at += count;
    }
    buffer[at] = '\0';
    return buffer;
}

/* Emit runner-style display text for a generated fixed-lane vector carrier.
 * The caller supplies a buffer sized for WIDTH lanes, the formatter's maximum
 * output, and two separator bytes per lane. */
#define FABER_VECTOR_SHOW(NAME, WIDTH, FORMAT, LANE_BUFFER_SIZE)                         \
    static inline __attribute__((unused)) const char *faber_vector_##NAME##_text(        \
        faber_vector_##NAME value, char *buffer) {                                       \
        size_t at = 0;                                                                  \
        size_t lane;                                                                    \
        buffer[at++] = '[';                                                             \
        for (lane = 0; lane < (WIDTH); lane++) {                                        \
            char lane_buffer[LANE_BUFFER_SIZE];                                         \
            const char *text = FORMAT(value.lanes[lane], lane_buffer);                  \
            size_t length = strlen(text);                                               \
            if (lane > 0) {                                                             \
                buffer[at++] = ',';                                                     \
                buffer[at++] = ' ';                                                    \
            }                                                                           \
            memcpy(buffer + at, text, length);                                          \
            at += length;                                                               \
        }                                                                               \
        buffer[at++] = ']';                                                             \
        buffer[at] = '\0';                                                           \
        return buffer;                                                                  \
    }

/* ------------------------------------------------------------------------ */
/* The 64-bit fast path                                                     */
/* ------------------------------------------------------------------------ */

/* Checked operations record overflow or another exact-retry case in the
 * caller's flag. When the flag stays clear every exact intermediate equals its
 * `int64_t` value, so the fast result is the exact result; when it is set, the
 * caller re-evaluates the same pure expression through the exact helpers, which
 * give the exact value, trap and trap text. */
static inline int64_t faber_add_o(int64_t a, int64_t b, int *overflow) {
    int64_t sum;
    *overflow |= __builtin_add_overflow(a, b, &sum);
    return sum;
}

static inline int64_t faber_sub_o(int64_t a, int64_t b, int *overflow) {
    int64_t difference;
    *overflow |= __builtin_sub_overflow(a, b, &difference);
    return difference;
}

static inline int64_t faber_mul_o(int64_t a, int64_t b, int *overflow) {
    int64_t product;
    *overflow |= __builtin_mul_overflow(a, b, &product);
    return product;
}

/* Floor division of an `int64_t` by a constant other than 0 and -1: C's `/`
 * cannot overflow, and the floored quotient stays inside `int64_t`
 * (|b| >= 2 halves the magnitude; b == 1 never adjusts). */
static inline int64_t faber_fdiv_i64(int64_t a, int64_t b) {
    int64_t quotient = a / b;
    if (a % b != 0 && ((a < 0) != (b < 0))) {
        quotient -= 1;
    }
    return quotient;
}

/* Floor remainder by a constant other than 0 and -1, from C's `%` so no
 * product can overflow: the result takes the divisor's sign. */
static inline int64_t faber_fmod_i64(int64_t a, int64_t b) {
    int64_t remainder = a % b;
    if (remainder != 0 && ((remainder < 0) != (b < 0))) {
        remainder += b;
    }
    return remainder;
}

/* A dynamic divisor can be zero, and INT64_MIN % -1 is undefined in C even
 * though its mathematical remainder is zero. Ask the caller for the exact
 * fallback in either case rather than trapping before earlier exact arithmetic. */
static inline int64_t faber_fmod_o(int64_t a, int64_t b, int *overflow) {
    if (b == 0 || (a == INT64_MIN && b == -1)) {
        *overflow = 1;
        return 0;
    }
    return faber_fmod_i64(a, b);
}
