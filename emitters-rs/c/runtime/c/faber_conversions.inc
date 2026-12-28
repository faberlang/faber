/* ------------------------------------------------------------------------ */
/* Conversions (`↦`): each "try" reports 0 or why it failed; the program    */
/* either recovers (`⊥`) or ends with the runner's text for that failure    */
/* ------------------------------------------------------------------------ */

enum {
    FABER_CONV_OK = 0,
    FABER_CONV_SYNTAX = 1, /* the text is not a number */
    FABER_CONV_RANGE = 2,  /* a number, but outside the target */
    FABER_CONV_NEGATIVE = 3 /* a negative source where only magnitude is taken */
};

enum {
    FABER_CONV_TEXT_INT = 0,
    FABER_CONV_TEXT_FLOAT = 1,
    FABER_CONV_INT_INT = 2,
    FABER_CONV_FLOAT_INT = 3,
    FABER_CONV_TEXT_BOOL = 4,
    FABER_CONV_ASCII_PACK = 5,
    FABER_CONV_BYTES_TEXT = 6,
    FABER_CONV_CHAR_INT = 7,
    FABER_CONV_BYTES_ASCII = 8
};

FABER_TEXT_LITERAL(faber_conv_msg_text_int_syntax, "text to integer conversion failed", 33, 33);
FABER_TEXT_LITERAL(faber_conv_msg_text_int_range, "text to integer conversion out of range", 39, 39);
FABER_TEXT_LITERAL(faber_conv_msg_text_float, "text to float conversion failed", 31, 31);
FABER_TEXT_LITERAL(faber_conv_msg_text_bool, "text to bool conversion failed", 30, 30);
FABER_TEXT_LITERAL(faber_conv_msg_ascii_negative, "ascii packing cannot use a negative source", 42,
                   42);
FABER_TEXT_LITERAL(faber_conv_msg_ascii_width, "ascii packing exceeds the available width", 41, 41);
FABER_TEXT_LITERAL(faber_conv_msg_bytes_text, "list<b8> to text conversion failed", 34, 34);
FABER_TEXT_LITERAL(faber_conv_msg_bytes_ascii, "list<b8> to ascii conversion failed", 35, 35);
FABER_TEXT_LITERAL(faber_conv_msg_char_int, "character to integer conversion failed", 38, 38);
FABER_TEXT_LITERAL(faber_conv_msg_int_int, "integer conversion out of range", 31, 31);
FABER_TEXT_LITERAL(faber_conv_msg_float_int, "float to integer conversion out of range", 40, 40);

static inline faber_text faber_conv_reason_text(int kind, int why) {
    switch (kind) {
    case FABER_CONV_TEXT_INT:
        return why == FABER_CONV_SYNTAX ? faber_conv_msg_text_int_syntax.s
                                        : faber_conv_msg_text_int_range.s;
    case FABER_CONV_TEXT_FLOAT:
        return faber_conv_msg_text_float.s;
    case FABER_CONV_TEXT_BOOL:
        return faber_conv_msg_text_bool.s;
    case FABER_CONV_ASCII_PACK:
        return why == FABER_CONV_NEGATIVE ? faber_conv_msg_ascii_negative.s
                                          : faber_conv_msg_ascii_width.s;
    case FABER_CONV_BYTES_TEXT:
        return faber_conv_msg_bytes_text.s;
    case FABER_CONV_BYTES_ASCII:
        return faber_conv_msg_bytes_ascii.s;
    case FABER_CONV_CHAR_INT:
        return faber_conv_msg_char_int.s;
    case FABER_CONV_INT_INT:
        return faber_conv_msg_int_int.s;
    default:
        return faber_conv_msg_float_int.s;
    }
}

static inline const char *faber_conv_reason(int kind, int why) {
    return faber_conv_reason_text(kind, why);
}

static inline const char *faber_conv_type_word(const char *label) {
    if (strcmp(label, "numerus") == 0) return "integer";
    if (strcmp(label, "fractus") == 0) return "float";
    if (strcmp(label, "textus") == 0) return "text";
    if (strcmp(label, "bivalens") == 0) return "bool";
    if (strcmp(label, "instans") == 0) return "instant";
    if (strcmp(label, "littera") == 0) return "character";
    if (strcmp(label, "decimal") == 0) return "decimal";
    if (strcmp(label, "valor") == 0) return "value";
    if (strcmp(label, "lista") == 0) return "list";
    if (strcmp(label, "verba") == 0) return "words";
    if (strcmp(label, "paginae") == 0) return "pages";
    if (strcmp(label, "ranged lista") == 0) return "ranged list";
    if (strcmp(label, "tabula") == 0) return "map";
    if (strcmp(label, "genus") == 0) return "record";
    if (strcmp(label, "nihil") == 0) return "none";
    if (strcmp(label, "sermo") == 0) return "channel";
    return label;
}

static inline int faber_conv_fault_fmt(char *buf, size_t cap, bool out_of_range, const char *from,
                                       const char *to) {
    const char *f = faber_conv_type_word(from);
    const char *t = faber_conv_type_word(to);
    const char *code = out_of_range ? faber_fault_code("ConversioFault", "OutOfRange")
                                    : faber_fault_code("ConversioFault", "Failed");
    if (code == NULL) {
        faber_trap("unknown conversion fault");
    }
    if (!out_of_range) {
        return snprintf(buf, cap, "[%s] %s to %s conversion failed", code, f, t);
    }
    if (strcmp(f, "integer") == 0 && strcmp(t, "integer") == 0) {
        return snprintf(buf, cap, "[%s] integer conversion out of range", code);
    }
    if (strcmp(f, "float") == 0 && strcmp(t, "integer") == 0) {
        return snprintf(buf, cap, "[%s] float to integer conversion out of range", code);
    }
    if (strcmp(f, t) == 0) {
        return snprintf(buf, cap, "[%s] %s conversion out of range", code, t);
    }
    return snprintf(buf, cap, "[%s] %s to %s conversion out of range", code, f, t);
}

static inline faber_text faber_conv_fault_show(faber_arena *arena, bool out_of_range,
                                               const char *from, const char *to) {
    char stack[256];
    int need = faber_conv_fault_fmt(stack, sizeof stack, out_of_range, from, to);
    if (need < 0) {
        faber_trap("out of memory");
    }
    if ((size_t)need < sizeof stack) {
        return faber_text_make(arena, stack, (size_t)need,
                               faber_text_count_cps(stack, (size_t)need));
    }
    char *buffer = faber_alloc(arena, sizeof(faber_text_header) + (size_t)need + 1);
    char *text = buffer + sizeof(faber_text_header);
    int wrote = faber_conv_fault_fmt(text, (size_t)need + 1, out_of_range, from, to);
    if (wrote < 0) {
        faber_trap("out of memory");
    }
    return faber_text_seal(buffer, (size_t)wrote, faber_text_count_cps(text, (size_t)wrote));
}

static inline void faber_conv_fault_fprint(FILE *out, bool out_of_range, const char *from,
                                           const char *to) {
    const char *f = faber_conv_type_word(from);
    const char *t = faber_conv_type_word(to);
    const char *code = out_of_range ? faber_fault_code("ConversioFault", "OutOfRange")
                                    : faber_fault_code("ConversioFault", "Failed");
    if (code == NULL) {
        faber_trap("unknown conversion fault");
    }
    if (!out_of_range) {
        fprintf(out, "[%s] %s to %s conversion failed", code, f, t);
    } else if (strcmp(f, "integer") == 0 && strcmp(t, "integer") == 0) {
        fprintf(out, "[%s] integer conversion out of range", code);
    } else if (strcmp(f, "float") == 0 && strcmp(t, "integer") == 0) {
        fprintf(out, "[%s] float to integer conversion out of range", code);
    } else if (strcmp(f, t) == 0) {
        fprintf(out, "[%s] %s conversion out of range", code, t);
    } else {
        fprintf(out, "[%s] %s to %s conversion out of range", code, f, t);
    }
}

static inline _Noreturn void faber_conv_fail(int kind, int why) {
    faber_trap_class(faber_conv_reason(kind, why), EX_DATAERR);
}

/* `numerus ↦ ascii<N> via hex|bin|oct`: the zero-padded fixed-width digits
 * in `arena`. Returns NULL when the value is negative or its digits do not
 * fit `width`, with `*why` set to the runner's code; the caller traps or
 * takes the `⊥` fallback. */
static inline faber_text faber_try_ascii_pack(faber_arena *arena, faber_i128 value, int radix,
                                              int64_t width, int *why) {
    static const char alphabet[] = "0123456789abcdef";
    char reversed[72];
    size_t count = 0;
    uint64_t magnitude;
    char *out;
    size_t at;
    if (value < 0) {
        *why = FABER_CONV_NEGATIVE;
        return NULL;
    }
    magnitude = (uint64_t)value;
    if (magnitude == 0) {
        reversed[count++] = '0';
    }
    while (magnitude > 0) {
        reversed[count++] = alphabet[magnitude % (uint64_t)radix];
        magnitude /= (uint64_t)radix;
    }
    if ((int64_t)count > width) {
        *why = FABER_CONV_RANGE;
        return NULL;
    }
    *why = FABER_CONV_OK;
    out = faber_alloc(arena, sizeof(faber_text_header) + (size_t)width + 1);
    {
        char *digits = out + sizeof(faber_text_header);
        for (at = 0; at < (size_t)width - count; at++) {
            digits[at] = '0';
        }
        for (at = 0; at < count; at++) {
            digits[width - 1 - (int64_t)at] = reversed[at];
        }
        digits[width] = '\0';
    }
    return faber_text_seal(out, (size_t)width, width);
}

/* `numerus ↦ numerus` into a width: in range or not. */
static inline int faber_try_int(faber_i128 value, faber_i128 low, faber_i128 high,
                                faber_i128 *out) {
    *out = value;
    return value >= low && value <= high ? FABER_CONV_OK : FABER_CONV_RANGE;
}

/* `textus ↦ numerus [via hex|bin|oct]`: an optional sign, then digits of the
 * radix and nothing else. A run of digits past the exact range is a number
 * outside every width. */
static inline int faber_try_text_int(faber_text text, int radix, faber_i128 low, faber_i128 high,
                                     faber_i128 *out) {
    const char *p = text;
    bool negative = false;
    faber_i128 value = 0;
    const faber_i128 saturated = (faber_i128)1 << 100;
    if (*p == '+' || *p == '-') {
        negative = *p == '-';
        p++;
    }
    if (*p == '\0') {
        return FABER_CONV_SYNTAX;
    }
    for (; *p != '\0'; p++) {
        int digit;
        if (*p >= '0' && *p <= '9') {
            digit = *p - '0';
        } else if (*p >= 'a' && *p <= 'z') {
            digit = *p - 'a' + 10;
        } else if (*p >= 'A' && *p <= 'Z') {
            digit = *p - 'A' + 10;
        } else {
            return FABER_CONV_SYNTAX;
        }
        if (digit >= radix) {
            return FABER_CONV_SYNTAX;
        }
        if (value < saturated) {
            value = value * radix + digit;
        }
    }
    *out = negative ? -value : value;
    return *out >= low && *out <= high ? FABER_CONV_OK : FABER_CONV_RANGE;
}

/* Whether `length` bytes are one well-formed UTF-8 text: no overlong form,
 * no surrogate, nothing past U+10FFFF, and no `0x00` byte. The text carrier
 * is NUL-terminated, so a zero byte has no text value at all. */
static inline bool faber_utf8_well_formed(const unsigned char *source, size_t length) {
    size_t at = 0;
    while (at < length) {
        unsigned char lead = source[at];
        size_t width = 1;
        uint32_t least = 0;
        uint32_t cp;
        size_t step;
        if (lead == 0x00) {
            return false;
        }
        if (lead >= 0x80) {
            if (lead >= 0xC2 && lead <= 0xDF) {
                width = 2;
                least = 0x80;
            } else if (lead >= 0xE0 && lead <= 0xEF) {
                width = 3;
                least = 0x800;
            } else if (lead >= 0xF0 && lead <= 0xF4) {
                width = 4;
                least = 0x10000;
            } else {
                return false;
            }
            if (length - at < width) {
                return false;
            }
            for (step = 1; step < width; step++) {
                if ((source[at + step] & 0xC0) != 0x80) {
                    return false;
                }
            }
            cp = faber_utf8_decode(source + at, width);
            if (cp < least || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                return false;
            }
        }
        at += width;
    }
    return true;
}

/* `lista<b8> ↦ string`: the UTF-8 decode, sealing the very bytes the list
 * holds. An ill-formed sequence fails, and so does any `0x00` byte: the
 * carrier has no text value for it, so the conversion fails exactly like a
 * bad sequence rather than truncating the text. `*why` is FABER_CONV_RANGE on
 * failure and the caller either traps or takes the `⊥` fallback. */
static inline faber_text faber_try_bytes_text(faber_arena *arena, const faber_list_b8 *bytes,
                                              int *why) {
    size_t length = (size_t)bytes->len;
    char *buffer;
    char *text;
    if (!faber_utf8_well_formed(bytes->items, length)) {
        *why = FABER_CONV_RANGE;
        return NULL;
    }
    *why = FABER_CONV_OK;
    buffer = faber_alloc(arena, sizeof(faber_text_header) + length + 1);
    text = buffer + sizeof(faber_text_header);
    if (length > 0) {
        memcpy(text, bytes->items, length);
    }
    text[length] = '\0';
    return faber_text_seal(buffer, length, faber_text_count_cps(text, length));
}

static inline faber_text faber_try_bytes_ascii(faber_arena *arena, const faber_list_b8 *bytes,
                                               int *why) {
    size_t length = (size_t)bytes->len;
    size_t at;
    for (at = 0; at < length; at++) {
        /* C's counted-text carrier cannot preserve an embedded NUL. */
        if (bytes->items[at] == 0 || bytes->items[at] >= 0x80) {
            *why = FABER_CONV_RANGE;
            return NULL;
        }
    }
    *why = FABER_CONV_OK;
    return faber_text_make(arena, (const char *)bytes->items, length, (int64_t)length);
}

/* `string ↦ lista<b8>`: the UTF-8 encode, the header's byte count copied out.
 * It cannot fail: a text never carries a NUL byte. */
static inline faber_list_b8 *faber_text_bytes(faber_arena *arena, faber_text text) {
    size_t length = (size_t)faber_text_hdr(text)->bytes;
    faber_list_b8 *bytes = faber_list_b8_new(arena, (int64_t)length);
    if (length > 0) {
        memcpy(bytes->items, text, length);
    }
    bytes->len = (int64_t)length;
    return bytes;
}

static inline bool faber_ascii_equal_nocase(const char *a, const char *b) {
    for (; *a != '\0' && *b != '\0'; a++, b++) {
        char x = *a >= 'A' && *a <= 'Z' ? (char)(*a - 'A' + 'a') : *a;
        if (x != *b) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

/* `textus ↦ fractus`, as Rust's `f64::from_str` reads it: an optional sign,
 * then `inf`, `infinity`, `nan` (any case) or decimal digits with an optional
 * point and exponent. No whitespace, no hex, no digit separators. */
static inline int faber_try_text_float(faber_text text, double *out) {
    const char *p = text;
    size_t digits = 0;
    if (*p == '+' || *p == '-') {
        p++;
    }
    if (faber_ascii_equal_nocase(p, "inf") || faber_ascii_equal_nocase(p, "infinity") ||
        faber_ascii_equal_nocase(p, "nan")) {
        *out = strtod(text, NULL);
        return FABER_CONV_OK;
    }
    while (*p >= '0' && *p <= '9') {
        p++;
        digits++;
    }
    if (*p == '.') {
        p++;
        while (*p >= '0' && *p <= '9') {
            p++;
            digits++;
        }
    }
    if (digits == 0) {
        return FABER_CONV_SYNTAX;
    }
    if (*p == 'e' || *p == 'E') {
        size_t exponent = 0;
        p++;
        if (*p == '+' || *p == '-') {
            p++;
        }
        while (*p >= '0' && *p <= '9') {
            p++;
            exponent++;
        }
        if (exponent == 0) {
            return FABER_CONV_SYNTAX;
        }
    }
    if (*p != '\0') {
        return FABER_CONV_SYNTAX;
    }
    *out = strtod(text, NULL);
    return FABER_CONV_OK;
}

/* `fractus ↦ numerus via <mode>`: 0 floor, 1 ceiling, 2 truncate, 3 nearest
 * with ties to the even neighbour. NaN and anything outside the cap fail. */
static inline int faber_try_float_int(double value, int mode, faber_i128 low, faber_i128 high,
                                      faber_i128 *out) {
    double rounded;
    if (value != value) {
        return FABER_CONV_RANGE;
    }
    switch (mode) {
    case 0:
        rounded = floor(value);
        break;
    case 1:
        rounded = ceil(value);
        break;
    case 2:
        rounded = trunc(value);
        break;
    default: {
        double below = floor(value);
        double gap = value - below;
        if (gap < 0.5) {
            rounded = below;
        } else if (gap > 0.5) {
            rounded = below + 1.0;
        } else {
            rounded = fmod(below, 2.0) == 0.0 ? below : below + 1.0;
        }
        break;
    }
    }
    if (!(rounded >= -9223372036854775808.0 && rounded < 18446744073709551616.0)) {
        return FABER_CONV_RANGE;
    }
    *out = (faber_i128)rounded;
    return *out >= low && *out <= high ? FABER_CONV_OK : FABER_CONV_RANGE;
}

/* `fractus ↦ textus`: the shortest digits that read back, and no `.0` on an
 * integral value (`1.0 ↦ textus` is `1`), as Rust's `Display` writes it. */
static inline faber_text faber_float_display(faber_arena *arena, double value) {
    char buffer[FABER_F64_TEXT];
    const char *shown = faber_f64_text(value, buffer);
    size_t length = strlen(shown);
    if (length >= 2 && shown[length - 2] == '.' && shown[length - 1] == '0') {
        length -= 2;
    }
    return faber_text_make(arena, shown, length, (int64_t)length);
}

/* Heap-backed row-major tensor handles. A handle contains a pointer to shared
 * storage, including the flat data buffer and copied shape. C assignment aliases
 * the handle; call retain when creating an independently released copy, then
 * release every retained handle. Generated code currently keeps these values
 * through process exit, as it does for arena-owned collection values. */
