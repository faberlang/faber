/* ------------------------------------------------------------------------ */
/* Text operations: UTF-8, counted in code points as the runner counts      */
/* ------------------------------------------------------------------------ */

/* The byte length of the code point that starts at `p`, never past the
 * terminator (argument text need not be valid UTF-8). */
static inline size_t faber_utf8_step(const unsigned char *p) {
    size_t want = p[0] < 0x80 ? 1 : p[0] >= 0xF0 ? 4 : p[0] >= 0xE0 ? 3 : 2;
    size_t have = 1;
    while (have < want && p[have] != 0) {
        have++;
    }
    return have;
}

static inline uint32_t faber_utf8_decode(const unsigned char *p, size_t length) {
    uint32_t cp;
    switch (length) {
    case 1:
        return p[0];
    case 2:
        cp = (uint32_t)(p[0] & 0x1F) << 6;
        return cp | (uint32_t)(p[1] & 0x3F);
    case 3:
        cp = (uint32_t)(p[0] & 0x0F) << 12;
        cp |= (uint32_t)(p[1] & 0x3F) << 6;
        return cp | (uint32_t)(p[2] & 0x3F);
    default:
        cp = (uint32_t)(p[0] & 0x07) << 18;
        cp |= (uint32_t)(p[1] & 0x3F) << 12;
        cp |= (uint32_t)(p[2] & 0x3F) << 6;
        return cp | (uint32_t)(p[3] & 0x3F);
    }
}

static inline faber_text faber_text_copy(faber_arena *arena, const char *from, size_t length) {
    return faber_text_make(arena, from, length, faber_text_count_cps(from, length));
}

/* Copy a NUL-terminated temporary C string into the arena with a text header. */
static inline faber_text faber_text_from_cstr(faber_arena *arena, const char *text) {
    return faber_text_copy(arena, text, strlen(text));
}

static inline int64_t faber_text_length(faber_text text) {
    return faber_text_hdr(text)->cps;
}

/* The code points in `length` raw bytes: the walk `faber_text_length` used
 * to do, stopped at the given width (a fresh buffer or a prefix of a text,
 * so it never meets a NUL before the end). */
static inline int64_t faber_text_count_cps(const char *from, size_t length) {
    const unsigned char *p = (const unsigned char *)from;
    const unsigned char *end = p + length;
    int64_t count = 0;
    while (p < end) {
        p += faber_utf8_step(p);
        count++;
    }
    return count;
}

/* `textus ↦ string<N>`: the capacity is in code points and is checked at run
 * time (the typechecker proves a literal fits). Mirrors the runner's
 * bounded-text store. */
static inline faber_text faber_bounded_text(faber_text text, int64_t capacity) {
    if (faber_text_length(text) > capacity) {
        faber_trap_class("text to bounded text conversion failed", EX_DATAERR);
    }
    return text;
}

/* `ascii<N> ↦ ascii<M>` (D7 resize): the text stays when it fits the new
 * capacity in code points, and the program ends otherwise. */
static inline faber_text faber_bounded_ascii(faber_text text, int64_t capacity) {
    if (faber_text_length(text) > capacity) {
        faber_trap_class("ascii to bounded ascii conversion failed", EX_DATAERR);
    }
    return text;
}

/* `s.slice(from, to)`: code-point positions. Valid windows are copied; an
 * invalid window aborts with the runner's bounds payload instead of silently
 * clamping the requested endpoint. */
static inline faber_text faber_text_slice(faber_arena *arena, faber_text text, faber_i128 from,
                                          faber_i128 to) {
    const unsigned char *start = (const unsigned char *)text;
    const unsigned char *end;
    faber_i128 index = 0;
    int64_t length = faber_text_length(text);
    if (from < 0 || from > to || to > length) {
        char from_text[41];
        char to_text[41];
        char length_text[41];
        char reason[160];
        (void)snprintf(reason, sizeof reason, "slice_out_of_range %s %s %s",
                       faber_i128_text(from, from_text), faber_i128_text(to, to_text),
                       faber_i128_text(length, length_text));
        faber_abort(reason);
    }
    if (from == to) {
        return faber_text_empty.s;
    }
    while (*start != 0 && index < from) {
        start += faber_utf8_step(start);
        index++;
    }
    end = start;
    while (*end != 0 && index < to) {
        end += faber_utf8_step(end);
        index++;
    }
    return faber_text_make(arena, (const char *)start, (size_t)(end - start),
                           (int64_t)(index - from));
}

static inline void faber_text_check_index(faber_i128 index) {
    if (index < 0) {
        faber_trap("expected non-negative integer index");
    }
}

/* Bracket windows validate bounds and count Unicode scalars. */
static inline faber_text faber_text_window(faber_arena *arena, faber_text text,
                                           faber_i128 from, faber_i128 to,
                                           faber_i128 step, int inclusive) {
    const unsigned char *p = (const unsigned char *)text;
    int64_t length = faber_text_length(text);
    size_t bytes = strlen(text), used = 0;
    int64_t count = 0;
    faber_text_check_index(from);
    faber_text_check_index(to);
    if (step <= 0 || (faber_u128)step > SIZE_MAX) faber_trap("interval step must be positive");
    /* Faber integer bounds fit in i64 or u64; i128 holds the exclusive end. */
    if (inclusive) to++;
    if (from > to || to > length) {
        char from_text[41], to_text[41], length_text[41], reason[160];
        (void)snprintf(reason, sizeof reason, "text range %s‥%s outside 0‥%s",
                       faber_i128_text(from, from_text), faber_i128_text(to, to_text),
                       faber_i128_text(length, length_text));
        faber_trap(reason);
    }
    if (from == to) return faber_text_empty.s;
    char *buffer = faber_alloc(arena, bytes + 1);
    for (faber_i128 i = 0; i < to; i++) {
        size_t width = faber_utf8_step(p);
        if (i >= from && (i - from) % step == 0) {
            memcpy(buffer + used, p, width);
            used += width;
            count++;
        }
        p += width;
    }
    return faber_text_make(arena, buffer, used, count);
}

/* `s[i]`: the Unicode scalar at `index`, in the `char` carrier's code-point form. */
static inline uint32_t faber_text_char(faber_text text, faber_i128 index) {
    const unsigned char *p = (const unsigned char *)text;
    faber_i128 at = 0;
    faber_text_check_index(index);
    while (*p != 0 && at < index) {
        p += faber_utf8_step(p);
        at++;
    }
    if (*p == 0) {
        faber_trap("text index out of bounds");
    }
    return faber_utf8_decode(p, faber_utf8_step(p));
}

static inline bool faber_text_contains(faber_text text, faber_text needle) {
    return strstr(text, needle) != NULL;
}

static inline bool faber_text_starts_with(faber_text text, faber_text prefix) {
    size_t prefix_length = (size_t)faber_text_hdr(prefix)->bytes;
    return strncmp(text, prefix, prefix_length) == 0;
}

static inline bool faber_text_ends_with(faber_text text, faber_text suffix) {
    size_t text_length = (size_t)faber_text_hdr(text)->bytes;
    size_t suffix_length = (size_t)faber_text_hdr(suffix)->bytes;
    return suffix_length <= text_length &&
           memcmp(text + text_length - suffix_length, suffix, suffix_length) == 0;
}

/* Case mapping covers ASCII and the one-to-one Latin-1 alphabet mappings. Other
 * non-ASCII code points are refused rather than silently mapped differently. */
static inline faber_text faber_text_case(faber_arena *arena, faber_text text, bool upper) {
    size_t length = (size_t)faber_text_hdr(text)->bytes;
    char *buffer = faber_alloc(arena, sizeof(faber_text_header) + length + 1);
    unsigned char *out = (unsigned char *)buffer + sizeof(faber_text_header);
    const unsigned char *p = (const unsigned char *)text;
    size_t written = 0;
    int64_t codepoints = 0;
    while (*p != 0) {
        size_t step = faber_utf8_step(p);
        uint32_t cp = faber_utf8_decode(p, step);
        uint32_t mapped = cp;
        if (cp < 0x80) {
            if (upper && cp >= 'a' && cp <= 'z') {
                mapped = cp - 'a' + 'A';
            } else if (!upper && cp >= 'A' && cp <= 'Z') {
                mapped = cp - 'A' + 'a';
            }
        } else if (upper && cp == 0x00DF) {
            faber_abort("unsupported on target c: expanding case mapping");
        } else if (upper && cp == 0x00FF) {
            faber_abort("unsupported on target c: case mapping outside Latin-1");
        } else if (upper && ((cp >= 0x00E0 && cp <= 0x00F6) ||
                             (cp >= 0x00F8 && cp <= 0x00FE))) {
            mapped = cp - 0x20;
        } else if (!upper && ((cp >= 0x00C0 && cp <= 0x00D6) ||
                              (cp >= 0x00D8 && cp <= 0x00DE))) {
            mapped = cp + 0x20;
        } else if (cp >= 0x80 && cp <= 0xFF) {
            /* No case change, but it is a supported Latin-1 code point. */
            mapped = cp;
        } else if (cp >= 0x80) {
            faber_abort("unsupported on target c: case mapping outside Latin-1");
        }
        if (mapped >= 0x80 && mapped <= 0xBF) {
            memcpy(out + written, p, step);
            written += step;
        } else if (mapped < 0x80) {
            out[written++] = (unsigned char)mapped;
        } else {
            out[written++] = 0xC3;
            out[written++] = (unsigned char)(mapped - 0x40);
        }
        p += step;
        codepoints++;
    }
    out[written] = '\0';
    return faber_text_seal(buffer, written, codepoints);
}

/* Unicode White_Space, which `trim` strips from both ends. */
static inline bool faber_is_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

static inline faber_text faber_text_trim(faber_arena *arena, faber_text text) {
    const unsigned char *start = (const unsigned char *)text;
    const unsigned char *end = start + strlen(text);
    while (*start != 0) {
        size_t step = faber_utf8_step(start);
        if (!faber_is_space(faber_utf8_decode(start, step))) {
            break;
        }
        start += step;
    }
    while (end > start) {
        const unsigned char *lead = end - 1;
        while (lead > start && (*lead & 0xC0) == 0x80) {
            lead--;
        }
        if (!faber_is_space(faber_utf8_decode(lead, (size_t)(end - lead)))) {
            break;
        }
        end = lead;
    }
    return faber_text_copy(arena, (const char *)start, (size_t)(end - start));
}

/* `s.split(sep)`, as Rust's `str::split`: an empty separator splits around
 * every code point, with an empty piece at each end. */
static inline faber_list_text *faber_text_split(faber_arena *arena, faber_text text,
                                                faber_text separator) {
    faber_list_text *list = faber_list_text_new(arena, 0);
    size_t separator_length = strlen(separator);
    const char *cursor = text;
    if (separator_length == 0) {
        const unsigned char *p = (const unsigned char *)text;
        faber_list_text_push(arena, list, faber_text_empty.s);
        while (*p != 0) {
            size_t step = faber_utf8_step(p);
            faber_list_text_push(arena, list, faber_text_copy(arena, (const char *)p, step));
            p += step;
        }
        faber_list_text_push(arena, list, faber_text_empty.s);
        return list;
    }
    for (;;) {
        const char *hit = strstr(cursor, separator);
        if (hit == NULL) {
            faber_list_text_push(arena, list, faber_text_copy(arena, cursor, strlen(cursor)));
            return list;
        }
        faber_list_text_push(arena, list, faber_text_copy(arena, cursor, (size_t)(hit - cursor)));
        cursor = hit + separator_length;
    }
}

/* `s.replace(from, to)`, as Rust's `str::replace`: an empty `from` matches
 * before every code point and at the end. */
static inline faber_text faber_text_replace(faber_arena *arena, faber_text text, faber_text from,
                                            faber_text to) {
    size_t from_length = strlen(from);
    size_t to_length = strlen(to);
    size_t text_length = strlen(text);
    size_t matches = 0;
    char *out;
    char *cursor;
    if (from_length == 0) {
        matches = (size_t)faber_text_length(text) + 1;
        out = faber_alloc(arena, sizeof(faber_text_header) + text_length + matches * to_length + 1);
        cursor = out + sizeof(faber_text_header);
        for (const unsigned char *p = (const unsigned char *)text;; p += faber_utf8_step(p)) {
            memcpy(cursor, to, to_length);
            cursor += to_length;
            if (*p == 0) {
                break;
            }
            memcpy(cursor, p, faber_utf8_step(p));
            cursor += faber_utf8_step(p);
        }
        *cursor = '\0';
        return faber_text_seal(out, (size_t)(cursor - out - sizeof(faber_text_header)),
                               faber_text_count_cps(out + sizeof(faber_text_header),
                                                    (size_t)(cursor - out -
                                                             sizeof(faber_text_header))));
    }
    for (const char *scan = strstr(text, from); scan != NULL; scan = strstr(scan + from_length, from)) {
        matches++;
    }
    out = faber_alloc(arena, sizeof(faber_text_header) + text_length + matches * to_length + 1);
    out[0] = '\0';
    cursor = out + sizeof(faber_text_header);
    for (const char *rest = text;;) {
        const char *hit = strstr(rest, from);
        if (hit == NULL) {
            size_t tail = strlen(rest);
            memcpy(cursor, rest, tail);
            cursor += tail;
            break;
        }
        memcpy(cursor, rest, (size_t)(hit - rest));
        cursor += hit - rest;
        memcpy(cursor, to, to_length);
        cursor += to_length;
        rest = hit + from_length;
    }
    *cursor = '\0';
    return faber_text_seal(out, (size_t)(cursor - out - sizeof(faber_text_header)),
                           faber_text_count_cps(out + sizeof(faber_text_header),
                                                (size_t)(cursor - out -
                                                         sizeof(faber_text_header))));
}
