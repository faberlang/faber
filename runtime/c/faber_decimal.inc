/* ------------------------------------------------------------------------ */
/* Exact decimals (d64)                                                     */
/* ------------------------------------------------------------------------ */

/* An unstored decimal: an exact `i128` carrier at its own scale, mirroring
 * runtime/rust/src/dec.rs. A stored `d64` cell holds one at scale 8 (its
 * carrier is the scaled `i64` value). Arithmetic is exact on the carriers;
 * only a store rounds half-even to scale 8 and checks the `i64` range. */
typedef struct faber_dec {
    faber_i128 carrier;
    uint32_t scale;
} faber_dec;

static inline faber_dec faber_dec_make(faber_i128 carrier, uint32_t scale) {
    faber_dec value;
    value.carrier = carrier;
    value.scale = scale;
    return value;
}

static inline faber_dec faber_dec_of(int64_t value) {
    return faber_dec_make((faber_i128)value, 8);
}

static inline faber_dec faber_dec_int(faber_i128 value) {
    return faber_dec_make(value, 0);
}

/* 10^0 through 10^38, the powers representable by the carrier. */
static const faber_i128 faber_dec_powers[] = {
    (faber_i128)1ULL,
    (faber_i128)10ULL,
    (faber_i128)100ULL,
    (faber_i128)1000ULL,
    (faber_i128)10000ULL,
    (faber_i128)100000ULL,
    (faber_i128)1000000ULL,
    (faber_i128)10000000ULL,
    (faber_i128)100000000ULL,
    (faber_i128)1000000000ULL,
    (faber_i128)10000000000ULL,
    (faber_i128)100000000000ULL,
    (faber_i128)1000000000000ULL,
    (faber_i128)10000000000000ULL,
    (faber_i128)100000000000000ULL,
    (faber_i128)1000000000000000ULL,
    (faber_i128)10000000000000000ULL,
    (faber_i128)100000000000000000ULL,
    (faber_i128)1000000000000000000ULL,
    (faber_i128)10000000000000000000ULL,
    ((faber_i128)10ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)100ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)1000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)10000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)100000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)1000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)10000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)100000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)1000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)10000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)100000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)1000000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)10000000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)100000000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)1000000000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)10000000000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)100000000000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)1000000000000000000ULL * (faber_i128)10000000000000000000ULL),
    ((faber_i128)10000000000000000000ULL * (faber_i128)10000000000000000000ULL)
};

static inline bool faber_dec_pow10_try(uint32_t digits, faber_i128 *out) {
    if (digits >= 39) {
        return false;
    }
    *out = faber_dec_powers[digits];
    return true;
}

static inline faber_i128 faber_dec_pow10(uint32_t digits, const char *message) {
    faber_i128 factor;
    if (!faber_dec_pow10_try(digits, &factor)) {
        faber_trap(message);
    }
    return factor;
}

static inline faber_i128 faber_dec_add_carrier(faber_i128 a, faber_i128 b, const char *message) {
    faber_i128 out;
    if (__builtin_add_overflow(a, b, &out)) {
        faber_trap(message);
    }
    return out;
}

static inline faber_i128 faber_dec_sub_carrier(faber_i128 a, faber_i128 b, const char *message) {
    faber_i128 out;
    if (__builtin_sub_overflow(a, b, &out)) {
        faber_trap(message);
    }
    return out;
}

static inline faber_i128 faber_dec_mul_carrier(faber_i128 a, faber_i128 b, const char *message) {
    faber_i128 out;
    if (__builtin_mul_overflow(a, b, &out)) {
        faber_trap(message);
    }
    return out;
}

/* Divide by 2^k, then by 5^k via its inverse modulo 2^128. The
 * quotient bound rules out a wrapped product for nonmultiples of 5^k. */
static inline bool faber_dec_reduce(faber_u128 *mag, unsigned k, faber_u128 inverse,
                                    faber_u128 limit) {
    if ((*mag & (((faber_u128)1 << k) - 1)) != 0) {
        return false;
    }
    faber_u128 q = (*mag >> k) * inverse;
    if (q > limit) {
        return false;
    }
    *mag = q;
    return true;
}

/* A decimal whose scale is above 8 loses trailing zeros. */
static inline faber_dec faber_dec_norm(faber_dec value) {
    if (value.scale <= 8) {
        return value;
    }
    if (value.carrier == 0) {
        value.scale = 8;
        return value;
    }
    bool negative = value.carrier < 0;
    faber_u128 mag = negative ? (faber_u128)0 - (faber_u128)value.carrier
                              : (faber_u128)value.carrier;
    while (value.scale - 8 >= 8 &&
        faber_dec_reduce(&mag, 8, (((faber_u128)17540238603657894520ULL << 64) | 14368461155438497313ULL),
                         (((faber_u128)47223664828696ULL << 64) | 8340454787385052590ULL))) {
        value.scale -= 8;
    }
    if (value.scale - 8 >= 4 &&
        faber_dec_reduce(&mag, 4, (((faber_u128)5283147502710415582ULL << 64) | 15170602326218735249ULL),
                         (((faber_u128)29514790517935282ULL << 64) | 10802413329564313426ULL))) {
        value.scale -= 4;
    }
    if (value.scale - 8 >= 2 &&
        faber_dec_reduce(&mag, 2, (((faber_u128)2951479051793528258ULL << 64) | 10330176681277348905ULL),
                         (((faber_u128)737869762948382064ULL << 64) | 11805916207174113034ULL))) {
        value.scale -= 2;
    }
    if (value.scale > 8 &&
        faber_dec_reduce(&mag, 1, (((faber_u128)14757395258967641292ULL << 64) | 14757395258967641293ULL),
                         (((faber_u128)3689348814741910323ULL << 64) | 3689348814741910323ULL))) {
        value.scale -= 1;
    }
    value.carrier = (faber_i128)(negative ? (faber_u128)0 - mag : mag);
    return value;
}

static inline faber_i128 faber_dec_up(faber_dec value, uint32_t scale, const char *message) {
    if (value.scale == scale) {
        return value.carrier;
    }
    return faber_dec_mul_carrier(value.carrier, faber_dec_pow10(scale - value.scale, message),
                                 message);
}

/* Round-half-even division of two carriers (`denominator` nonzero). */
static inline faber_i128 faber_dec_rhe(faber_i128 numerator, faber_i128 denominator) {
    faber_i128 quotient;
    faber_i128 remainder;
    faber_u128 remainder_abs;
    faber_u128 denominator_abs;
    faber_u128 twice_remainder;
    faber_i128 step;
    if (denominator == 0) {
        faber_trap("integer division failed");
    }
    quotient = numerator / denominator;
    remainder = numerator % denominator;
    if (remainder == 0) {
        return quotient;
    }
    remainder_abs = remainder < 0 ? (faber_u128)(-remainder) : (faber_u128)remainder;
    denominator_abs = denominator < 0 ? (faber_u128)(-denominator) : (faber_u128)denominator;
    twice_remainder = remainder_abs * 2;
    if (!(twice_remainder > denominator_abs
          || (twice_remainder == denominator_abs && quotient % 2 != 0))) {
        return quotient;
    }
    step = ((numerator < 0) == (denominator < 0)) ? 1 : -1;
    return faber_dec_add_carrier(quotient, step, "decimal carrier is outside the declared width");
}

static inline faber_dec faber_dec_add(faber_dec a, faber_dec b) {
    uint32_t scale = a.scale > b.scale ? a.scale : b.scale;
    return faber_dec_norm(faber_dec_make(
        faber_dec_add_carrier(faber_dec_up(a, scale, "integer overflow"),
                              faber_dec_up(b, scale, "integer overflow"), "integer overflow"),
        scale));
}

static inline faber_dec faber_dec_sub(faber_dec a, faber_dec b) {
    uint32_t scale = a.scale > b.scale ? a.scale : b.scale;
    return faber_dec_norm(faber_dec_make(
        faber_dec_sub_carrier(faber_dec_up(a, scale, "integer overflow"),
                              faber_dec_up(b, scale, "integer overflow"), "integer overflow"),
        scale));
}

static inline faber_dec faber_dec_mul(faber_dec a, faber_dec b) {
    return faber_dec_norm(faber_dec_make(
        faber_dec_mul_carrier(a.carrier, b.carrier, "integer overflow"), a.scale + b.scale));
}

static inline faber_dec faber_dec_div(faber_dec a, faber_dec b) {
    uint32_t scale;
    if (b.carrier == 0) {
        faber_trap("integer division failed");
    }
    scale = a.scale > b.scale ? a.scale : b.scale;
    return faber_dec_norm(faber_dec_make(
        faber_dec_rhe(faber_dec_mul_carrier(a.carrier,
                                            faber_dec_pow10(scale + b.scale - a.scale,
                                                            "integer division failed"),
                                            "integer division failed"),
                      b.carrier),
        scale));
}

static inline faber_dec faber_dec_rem(faber_dec a, faber_dec b) {
    uint32_t scale = a.scale > b.scale ? a.scale : b.scale;
    faber_i128 x = faber_dec_up(a, scale, "integer overflow");
    faber_i128 y = faber_dec_up(b, scale, "integer overflow");
    faber_i128 r;
    if (y == 0) {
        faber_trap("integer division failed");
    }
    /* `checked_rem` on the i128 extreme pair defaults to zero, as the runner. */
    if (x < 0 && y == -1 && (faber_u128)x == ((faber_u128)1 << 127)) {
        r = 0;
    } else {
        r = x % y;
    }
    if (r != 0 && ((r < 0) != (y < 0))) {
        r += y;
    }
    return faber_dec_norm(faber_dec_make(r, scale));
}

static inline faber_dec faber_dec_neg(faber_dec a) {
    faber_i128 neg;
    if (__builtin_sub_overflow((faber_i128)0, a.carrier, &neg)) {
        faber_trap("integer overflow");
    }
    return faber_dec_norm(faber_dec_make(neg, a.scale));
}

/* Three-way comparison: -1, 0 or 1. An operand too large to align compares
 * by its sign, as the runner's `cmp` does. */
static inline int faber_dec_cmp(faber_dec a, faber_dec b) {
    if (a.scale == b.scale) {
        return a.carrier < b.carrier ? -1 : a.carrier > b.carrier ? 1 : 0;
    }
    uint32_t scale = a.scale > b.scale ? a.scale : b.scale;
    faber_i128 x = 0;
    faber_i128 y = 0;
    bool x_ok = true;
    bool y_ok = true;
    faber_i128 factor_x = 0;
    faber_i128 factor_y = 0;
    if (a.scale < scale) {
        x_ok = faber_dec_pow10_try(scale - a.scale, &factor_x)
               && !__builtin_mul_overflow(a.carrier, factor_x, &x);
    } else {
        x = a.carrier;
    }
    if (b.scale < scale) {
        y_ok = faber_dec_pow10_try(scale - b.scale, &factor_y)
               && !__builtin_mul_overflow(b.carrier, factor_y, &y);
    } else {
        y = b.carrier;
    }
    if (x_ok && y_ok) {
        return x < y ? -1 : x > y ? 1 : 0;
    }
    if (!x_ok && !y_ok) {
        if (a.carrier < 0 && b.carrier >= 0) {
            return -1;
        }
        if (a.carrier >= 0 && b.carrier < 0) {
            return 1;
        }
        return 0;
    }
    if (!x_ok) {
        return a.carrier < 0 ? -1 : 1;
    }
    return b.carrier < 0 ? 1 : -1;
}

/* The display text into `out` (at least 48 bytes): trailing fraction zeros
 * trimmed, no point when the fraction vanishes (D2.6). */
static inline const char *faber_dec_text_into(faber_dec value, char *out) {
    char raw[48];
    char full[48];
    const char *digits = faber_i128_text(value.carrier, raw);
    bool negative = *digits == '-';
    size_t length;
    size_t width;
    size_t pad;
    size_t integer_len;
    size_t fraction_end;
    char *cursor = out;
    if (negative) {
        digits++;
    }
    length = strlen(digits);
    width = (size_t)value.scale + 1;
    if (width < length) {
        width = length;
    }
    for (pad = 0; pad + length < width; pad++) {
        full[pad] = '0';
    }
    memcpy(full + pad, digits, length + 1);
    integer_len = width - value.scale;
    fraction_end = width;
    while (fraction_end > integer_len && full[fraction_end - 1] == '0') {
        fraction_end--;
    }
    if (negative) {
        *cursor++ = '-';
    }
    memcpy(cursor, full, integer_len);
    cursor += integer_len;
    if (fraction_end > integer_len) {
        *cursor++ = '.';
        memcpy(cursor, full + integer_len, fraction_end - integer_len);
        cursor += fraction_end - integer_len;
    }
    *cursor = '\0';
    return out;
}

static inline faber_text faber_dec_fmt(faber_arena *arena, faber_dec value) {
    char buffer[48];
    const char *text = faber_dec_text_into(value, buffer);
    size_t length = strlen(text);
    return faber_text_make(arena, text, length, (int64_t)length);
}

/* Round half-even to scale 8; false when the rounded carrier leaves `i64`. */
static inline bool faber_dec_try_store(faber_dec value, int64_t *out) {
    faber_i128 rounded;
    faber_i128 factor;
    if (value.scale > 8) {
        if (!faber_dec_pow10_try(value.scale - 8, &factor)) {
            return false;
        }
        rounded = faber_dec_rhe(value.carrier, factor);
    } else {
        if (!faber_dec_pow10_try(8 - value.scale, &factor)
            || __builtin_mul_overflow(value.carrier, factor, &rounded)) {
            return false;
        }
    }
    if (rounded < INT64_MIN || rounded > INT64_MAX) {
        return false;
    }
    *out = (int64_t)rounded;
    return true;
}

static inline int64_t faber_dec_store(faber_dec value, const char *at, const char *inferred) {
    int64_t stored;
    if (!faber_dec_try_store(value, &stored)) {
        char text[48];
        fprintf(stderr, "error: %s does not fit in `d64` (%s)%s\n",
                faber_dec_text_into(value, text), at, inferred);
        exit(EX_SOFTWARE);
    }
    return stored;
}

/* Round to an integer; the four hints the conversio rows name. */
static inline faber_i128 faber_dec_round(faber_dec value) {
    return faber_dec_rhe(value.carrier, faber_dec_pow10(value.scale, "integer overflow"));
}

static inline faber_i128 faber_dec_round_floor(faber_dec value) {
    faber_i128 factor = faber_dec_pow10(value.scale, "integer overflow");
    faber_i128 quotient = value.carrier / factor;
    if (value.carrier % factor < 0) {
        quotient -= 1;
    }
    return quotient;
}

static inline faber_i128 faber_dec_round_ceil(faber_dec value) {
    faber_i128 factor = faber_dec_pow10(value.scale, "integer overflow");
    faber_i128 quotient = value.carrier / factor;
    if (value.carrier % factor > 0) {
        quotient += 1;
    }
    return quotient;
}

static inline faber_i128 faber_dec_round_trunc(faber_dec value) {
    return value.carrier / faber_dec_pow10(value.scale, "integer overflow");
}

static inline double faber_dec_f64(faber_dec value) {
    faber_i128 factor;
    if (faber_dec_pow10_try(value.scale, &factor)) {
        return (double)value.carrier / (double)factor;
    }
    return (double)value.carrier / pow(10.0, (double)value.scale);
}

/* Parse decimal digit text (`4.2`, `1e-3`, `42`) to the carrier scaled by
 * `scale_digits`, rounding half-even. Returns 0, 1 when the text is not a
 * number, or 2 when the carrier is beyond `faber_i128`. */
static inline int faber_dec_try_parse(faber_text text, uint32_t scale_digits, faber_dec *out) {
    const char *rest = text;
    bool negative;
    bool seen_digit = false;
    faber_i128 mantissa = 0;
    int32_t exp10 = 0;
    int shift;
    if (*rest == '-') {
        negative = true;
        rest++;
    } else {
        negative = false;
        if (*rest == '+') {
            rest++;
        }
    }
    while (*rest >= '0' && *rest <= '9') {
        if (__builtin_mul_overflow(mantissa, (faber_i128)10, &mantissa)
            || __builtin_add_overflow(mantissa, (faber_i128)(*rest - '0'), &mantissa)) {
            return 2;
        }
        seen_digit = true;
        rest++;
    }
    if (*rest == '.') {
        rest++;
        while (*rest >= '0' && *rest <= '9') {
            if (__builtin_mul_overflow(mantissa, (faber_i128)10, &mantissa)
                || __builtin_add_overflow(mantissa, (faber_i128)(*rest - '0'), &mantissa)) {
                return 2;
            }
            exp10 -= 1;
            seen_digit = true;
            rest++;
        }
    }
    if (*rest == 'e' || *rest == 'E') {
        int32_t sign = 1;
        int32_t e = 0;
        const char *exp = rest + 1;
        if (*exp == '-') {
            sign = -1;
            exp++;
        } else if (*exp == '+') {
            exp++;
        }
        if (*exp < '0' || *exp > '9') {
            return 1;
        }
        while (*exp >= '0' && *exp <= '9') {
            if (e > 100000000) {
                return 2;
            }
            e = e * 10 + (*exp - '0');
            exp++;
        }
        if (*exp != '\0') {
            return 1;
        }
        exp10 += sign * e;
    } else if (*rest != '\0') {
        return 1;
    }
    if (!seen_digit) {
        return 1;
    }
    if (negative) {
        mantissa = -mantissa;
    }
    shift = exp10 + (int32_t)scale_digits;
    if (shift >= 0) {
        faber_i128 factor;
        if (!faber_dec_pow10_try((uint32_t)shift, &factor)
            || __builtin_mul_overflow(mantissa, factor, &mantissa)) {
            return 2;
        }
        *out = faber_dec_make(mantissa, scale_digits);
        return 0;
    }
    {
        faber_i128 divisor;
        if (!faber_dec_pow10_try((uint32_t)(-shift), &divisor)) {
            /* A denominator beyond i128 cannot produce a non-zero carrier. */
            *out = faber_dec_make(0, scale_digits);
            return 0;
        }
        *out = faber_dec_make(faber_dec_rhe(mantissa, divisor), scale_digits);
        return 0;
    }
}

/* Parse decimal digit text as `faber_dec_try_parse` does; malformed text or a
 * carrier beyond `faber_i128` fails with the runner's text. */
static inline faber_dec faber_dec_parse(faber_text text, uint32_t scale_digits) {
    faber_dec parsed = faber_dec_make(0, scale_digits);
    int why = faber_dec_try_parse(text, scale_digits, &parsed);
    if (why == 1) {
        faber_trap_class("text to integer conversion failed", EX_DATAERR);
    }
    if (why != 0) {
        faber_trap("decimal carrier is outside the declared width");
    }
    return parsed;
}
