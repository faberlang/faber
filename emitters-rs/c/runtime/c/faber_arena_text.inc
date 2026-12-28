/* ------------------------------------------------------------------------ */
/* The arena                                                                */
/* ------------------------------------------------------------------------ */

/* Chunks from `malloc`, bump allocation aligned for the decimal carrier
 * (faber_i128) and max_align_t, nothing freed while the program runs.
 * The root arena belongs to `main` and reaches every function as the hidden
 * first parameter `faber_a`; there is no global current arena. */
typedef struct faber_chunk {
    struct faber_chunk *next;
    size_t size;
    size_t used;
    max_align_t alignment;
    unsigned char data[];
} faber_chunk;

typedef struct faber_arena {
    faber_chunk *head;
} faber_arena;

/* Transfer a child arena's chunks after its worker has joined. */
static inline void faber_arena_splice(faber_arena *root, faber_arena *child) {
    faber_chunk *chunk = child->head;
    if (chunk == NULL) return;
    while (chunk->next != NULL) chunk = chunk->next;
    chunk->next = root->head;
    root->head = child->head;
    child->head = NULL;
}

static inline size_t faber_collection_size_add(size_t left, size_t right) {
    if (right > SIZE_MAX - left) {
        faber_trap("collection allocation size overflow");
    }
    return left + right;
}

static inline size_t faber_collection_size_mul(size_t left, size_t right) {
    if (right != 0 && left > SIZE_MAX / right) {
        faber_trap("collection allocation size overflow");
    }
    return left * right;
}

static inline size_t faber_collection_count_size(int64_t count) {
    if (count < 0 || (uintmax_t)count > (uintmax_t)SIZE_MAX) {
        faber_trap("collection allocation size overflow");
    }
    return (size_t)count;
}

static inline size_t faber_collection_allocation_size(int64_t count, size_t item_size) {
    return faber_collection_size_mul(faber_collection_count_size(count), item_size);
}

static inline int64_t faber_collection_next_length(int64_t length) {
    if (length < 0 || length == INT64_MAX) {
        faber_trap("collection capacity overflow");
    }
    return length + 1;
}

static inline int64_t faber_collection_next_capacity(int64_t capacity) {
    if (capacity < 0) {
        faber_trap("negative collection capacity");
    }
    if (capacity < 4) {
        return 4;
    }
    if (capacity > INT64_MAX / 2) {
        faber_trap("collection capacity overflow");
    }
    return capacity * 2;
}

/* The slot count of a set or map index holding `count` entries at or below a
 * 0.7 load factor, as a power of two. */
static inline size_t faber_collection_index_capacity(int64_t count) {
    size_t capacity = 8;
    if (count < 0 || (uint64_t)count > UINT64_MAX / 10) {
        faber_trap("collection allocation size overflow");
    }
    while ((uint64_t)count * 10 >= (uint64_t)capacity * 7) {
        if (capacity > ((size_t)1 << 61)) {
            faber_trap("collection capacity overflow");
        }
        capacity <<= 1;
    }
    return capacity;
}

/* True when `count` entries in `capacity` index slots would pass the 0.7
 * load factor, so the index must grow before the next insert. */
static inline bool faber_collection_index_full(int64_t count, size_t capacity) {
    if (count < 0 || (uint64_t)count > UINT64_MAX / 10) {
        faber_trap("collection allocation size overflow");
    }
    return (uint64_t)count * 10 >= (uint64_t)capacity * 7;
}

/* The index hashes only spread keys; equality stays the family's EQ, so
 * NaN (never ==) is never found and signed zero (+0.0 == -0.0) shares one
 * bucket from either spelling. */
static inline uint64_t faber_hash_mix(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static inline uint64_t faber_hash_text_bytes(const char *text) {
    uint64_t hash = UINT64_C(1469598103934665603);
    for (; *text != '\0'; text++) {
        hash ^= (unsigned char)*text;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static inline uint64_t faber_hash_f64_key(double value) {
    double normalized = value + 0.0;
    uint64_t bits;
    memcpy(&bits, &normalized, sizeof bits);
    return faber_hash_mix(bits);
}

#define FABER_HASH_I64(value) faber_hash_mix((uint64_t)(int64_t)(value))
#define FABER_HASH_BOOL(value) faber_hash_mix((uint64_t)(value))
#define FABER_HASH_TEXT(value) faber_hash_text_bytes(value)
#define FABER_HASH_F64(value) faber_hash_f64_key(value)

static inline void *faber_alloc(faber_arena *arena, size_t size) {
    const size_t max_align = _Alignof(max_align_t);
    const size_t dec_align = _Alignof(faber_i128);
    const size_t align = max_align > dec_align ? max_align : dec_align;
    faber_chunk *chunk = arena->head;
    size_t capacity;
    if (chunk != NULL) {
        unsigned char *next = chunk->data + chunk->used;
        size_t pad = (align - (uintptr_t)next % align) % align;
        if (pad <= chunk->size - chunk->used && size <= chunk->size - chunk->used - pad) {
            chunk->used += pad + size;
            return next + pad;
        }
    }
    if (size > SIZE_MAX - sizeof(faber_chunk) - align) {
        faber_trap("out of memory");
    }
    capacity = size + align > 65536 ? size + align : 65536;
    chunk = malloc(sizeof(faber_chunk) + capacity);
    if (chunk == NULL) {
        faber_trap("out of memory");
    }
    chunk->next = arena->head;
    chunk->size = capacity;
    chunk->used = 0;
    arena->head = chunk;
    return faber_alloc(arena, size);
}

/* Initialize a single-chunk stack-backed arena over caller-owned storage.
 * Used by arena-elided static callers for indirect calls whose uniform value
 * ABI returns a fixed-size aggregate, avoiding heap allocation completely. */
static inline faber_arena faber_stack_arena_init(void *storage, size_t total_bytes) {
    faber_chunk *chunk = (faber_chunk *)storage;
    chunk->next = NULL;
    chunk->size = total_bytes - sizeof(faber_chunk);
    chunk->used = 0;
    return (faber_arena){ .head = chunk };
}

/* `read line` / `read`: one stdin line without its terminator, or all of
   stdin to EOF. EOF is the runner's Nil, so the result is NULL (none). An
   embedded NUL is rejected before the bytes are sealed into a text. */
static inline faber_text faber_text_make(faber_arena *arena, const char *from, size_t bytes,
                                         int64_t cps);
static inline int64_t faber_text_count_cps(const char *from, size_t length);
static inline const char *faber_read_line(faber_arena *arena) {
    size_t capacity = 128;
    size_t length = 0;
    char *buffer = malloc(capacity);
    int c;
    bool any = false;
    if (buffer == NULL) {
        faber_trap("out of memory");
    }
    while ((c = fgetc(stdin)) != EOF) {
        if (c == '\0') {
            free(buffer);
            faber_trap("text input contains NUL byte");
        }
        any = true;
        if (c == '\n') {
            break;
        }
        if (length + 1 >= capacity) {
            char *grown;
            capacity *= 2;
            grown = realloc(buffer, capacity);
            if (grown == NULL) {
                free(buffer);
                faber_trap("out of memory");
            }
            buffer = grown;
        }
        buffer[length++] = (char)c;
    }
    if (!any) {
        free(buffer);
        return NULL;
    }
    while (length > 0 && buffer[length - 1] == '\r') {
        length--;
    }
    {
        faber_text out =
            faber_text_make(arena, buffer, length, faber_text_count_cps(buffer, length));
        free(buffer);
        return out;
    }
}

static inline const char *faber_read_all(faber_arena *arena) {
    size_t capacity = 256;
    size_t length = 0;
    char *buffer = malloc(capacity);
    if (buffer == NULL) {
        faber_trap("out of memory");
    }
    for (;;) {
        size_t got;
        if (length + 1 >= capacity) {
            char *grown;
            capacity *= 2;
            grown = realloc(buffer, capacity);
            if (grown == NULL) {
                free(buffer);
                faber_trap("out of memory");
            }
            buffer = grown;
        }
        got = fread(buffer + length, 1, capacity - length - 1, stdin);
        if (got != 0 && memchr(buffer + length, '\0', got) != NULL) {
            free(buffer);
            faber_trap("text input contains NUL byte");
        }
        length += got;
        if (got == 0) {
            break;
        }
    }
    if (length == 0) {
        free(buffer);
        return NULL;
    }
    {
        faber_text out =
            faber_text_make(arena, buffer, length, faber_text_count_cps(buffer, length));
        free(buffer);
        return out;
    }
}

/* ------------------------------------------------------------------------ */
/* Text built at run time                                                   */
/* ------------------------------------------------------------------------ */

/* Every text carries its facts in a header placed just before the bytes: a
 * text value is still a plain NUL-terminated `const char *`, so printf,
 * strcmp, and strstr take it unchanged, while the length asks the header
 * instead of walking. The counts are written once, when the value is built;
 * text is immutable (R1), so they cannot go stale. Builders that know their
 * output is ASCII set both counts equal; UTF-8 builders count the code
 * points once, next to the copy they already do. */
typedef struct faber_text_header {
    int64_t bytes;
    int64_t cps;
} faber_text_header;

/* The layout a text literal shares with runtime-built texts: the header,
 * then the bytes. `FABER_TEXT_LITERAL(name, source, bytes, cps)` declares
 * one; the value is `name.s`. */
#define FABER_TEXT_LITERAL(NAME, SOURCE, BYTES, CPS)                                   \
    static const struct {                                                              \
        int64_t bytes;                                                                 \
        int64_t cps;                                                                   \
        char s[(BYTES) + 1];                                                           \
    } NAME = { (BYTES), (CPS), SOURCE }

struct faber_text_literal_probe {
    int64_t bytes;
    int64_t cps;
    char s[2];
};
_Static_assert(offsetof(struct faber_text_literal_probe, s) == sizeof(faber_text_header),
               "a text literal's bytes follow the same header a built text carries");

/* The shared empty text: a slice clamped to nothing, a split edge, a trim. */
FABER_TEXT_LITERAL(faber_text_empty, "", 0, 0);

static inline faber_text faber_text_copy(faber_arena *arena, const char *from, size_t length);

static inline const faber_text_header *faber_text_hdr(faber_text text) {
    return (const faber_text_header *)(const void *)(text - sizeof(faber_text_header));
}

/* Seal a buffer whose allocation reserved the header in front: writes the
 * counts and returns the text, the bytes just past the header. */
static inline faber_text faber_text_seal(char *buffer, size_t bytes, int64_t cps) {
    faber_text_header *header = (faber_text_header *)(void *)buffer;
    header->bytes = (int64_t)bytes;
    header->cps = cps;
    return buffer + sizeof *header;
}

/* A fresh text: the header, then a copy of `bytes` bytes from `from`, then
 * the NUL. */
static inline faber_text faber_text_make(faber_arena *arena, const char *from, size_t bytes,
                                          int64_t cps) {
    char *buffer = faber_alloc(arena, sizeof(faber_text_header) + bytes + 1);
    char *text = buffer + sizeof(faber_text_header);
    if (bytes > 0) {
        memcpy(text, from, bytes);
    }
    text[bytes] = '\0';
    return faber_text_seal(buffer, bytes, cps);
}

/* The shared text walker also handles a truncated UTF-8 sequence without reading
 * beyond the NUL-terminated payload. Its definitions live with the text methods. */
static inline size_t faber_utf8_step(const unsigned char *p);
static inline uint32_t faber_utf8_decode(const unsigned char *p, size_t length);

/* Decode one Unicode scalar from the runtime's UTF-8 text convention, advancing the byte
 * cursor. Valid text yields the Unicode scalar value; malformed input follows text indexing. */
static inline uint32_t faber_text_next(const char **cursor) {
    const unsigned char *at = (const unsigned char *)*cursor;
    size_t length = faber_utf8_step(at);
    uint32_t value = faber_utf8_decode(at, length);
    *cursor += length;
    return value;
}

/* Encode one Unicode scalar into caller-owned storage (`char[5]`) without
 * arena allocation, returning `out` as a NUL-terminated UTF-8 C string. */
static inline const char *faber_char_text_into(uint32_t value, char *out) {
    size_t count;
    if (value == 0) {
        faber_trap("text character contains NUL");
    }
    if (value <= 0x7F) {
        out[0] = (char)value;
        count = 1;
    } else if (value <= 0x7FF) {
        out[0] = (char)(0xC0 | (value >> 6));
        out[1] = (char)(0x80 | (value & 0x3F));
        count = 2;
    } else if (value <= 0xFFFF && (value < 0xD800 || value > 0xDFFF)) {
        out[0] = (char)(0xE0 | (value >> 12));
        out[1] = (char)(0x80 | ((value >> 6) & 0x3F));
        out[2] = (char)(0x80 | (value & 0x3F));
        count = 3;
    } else if (value >= 0x10000 && value <= 0x10FFFF) {
        out[0] = (char)(0xF0 | (value >> 18));
        out[1] = (char)(0x80 | ((value >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((value >> 6) & 0x3F));
        out[3] = (char)(0x80 | (value & 0x3F));
        count = 4;
    } else {
        faber_trap("invalid Unicode scalar");
    }
    out[count] = '\0';
    return out;
}

static inline faber_text faber_char_text(faber_arena *arena, uint32_t value) {
    char bytes[5];
    const char *text = faber_char_text_into(value, bytes);
    return faber_text_make(arena, text, strlen(text), 1);
}

static inline faber_text faber_concat(faber_arena *arena, faber_text a, faber_text b) {
    const faber_text_header *a_header = faber_text_hdr(a);
    const faber_text_header *b_header = faber_text_hdr(b);
    size_t bytes = faber_collection_size_add((size_t)a_header->bytes, (size_t)b_header->bytes);
    char *buffer = faber_alloc(arena, sizeof(faber_text_header) + bytes + 1);
    char *out = buffer + sizeof(faber_text_header);
    if (a_header->bytes > 0) {
        memcpy(out, a, (size_t)a_header->bytes);
    }
    if (b_header->bytes > 0) {
        memcpy(out + a_header->bytes, b, (size_t)b_header->bytes + 1);
    }
    return faber_text_seal(buffer, bytes, a_header->cps + b_header->cps);
}

static inline faber_text faber_int_text(faber_arena *arena, int64_t value) {
    char *buffer = faber_alloc(arena, sizeof(faber_text_header) + 21);
    char *out = buffer + sizeof(faber_text_header);
    int written = snprintf(out, 21, "%" PRId64, value);
    size_t bytes = written > 0 ? (size_t)written : 0;
    return faber_text_seal(buffer, bytes, (int64_t)bytes);
}

static inline faber_text faber_bits_text(faber_arena *arena, uint64_t value, int digits) {
    if (digits < 1) {
        digits = 1;
    } else if (digits > 16) {
        digits = 16;
    }
    if (digits < 16) {
        value &= (UINT64_C(1) << (digits * 4)) - 1;
    }
    size_t capacity = (size_t)digits + 3;
    char *buffer = faber_alloc(arena, sizeof(faber_text_header) + capacity);
    char *out = buffer + sizeof(faber_text_header);
    int written = snprintf(out, capacity, "0x%0*" PRIx64, digits, value);
    size_t bytes = written > 0 ? (size_t)written : 0;
    return faber_text_seal(buffer, bytes, (int64_t)bytes);
}

static inline faber_text faber_exact_text(faber_arena *arena, faber_i128 value) {
    char buffer[41];
    const char *text = faber_i128_text(value, buffer);
    size_t length = strlen(text);
    return faber_text_make(arena, text, length, (int64_t)length);
}

/* A template: `count` text pieces joined in one allocation. The pieces carry
 * their counts, so the totals come from the headers and nothing walks. */
static inline faber_text faber_join(faber_arena *arena, int count, ...) {
    va_list pieces;
    size_t total_bytes = 0;
    int64_t total_cps = 0;
    char *buffer;
    char *cursor;
    int index;
    va_start(pieces, count);
    for (index = 0; index < count; index++) {
        const faber_text_header *header = faber_text_hdr(va_arg(pieces, faber_text));
        total_bytes = faber_collection_size_add(total_bytes, (size_t)header->bytes);
        total_cps += header->cps;
    }
    va_end(pieces);
    buffer = faber_alloc(arena, sizeof(faber_text_header) + total_bytes + 1);
    cursor = buffer + sizeof(faber_text_header);
    va_start(pieces, count);
    for (index = 0; index < count; index++) {
        faber_text piece = va_arg(pieces, faber_text);
        const faber_text_header *header = faber_text_hdr(piece);
        if (header->bytes > 0) {
            memcpy(cursor, piece, (size_t)header->bytes);
            cursor += header->bytes;
        }
    }
    va_end(pieces);
    *cursor = '\0';
    return faber_text_seal(buffer, total_bytes, total_cps);
}

/* A float's text in the arena, for a template hole or a display. */
static inline faber_text faber_float_text(faber_arena *arena, double value) {
    char buffer[FABER_F64_TEXT];
    const char *text = faber_f64_text(value, buffer);
    size_t length = strlen(text);
    return faber_text_make(arena, text, length, (int64_t)length);
}

/* A binary32's text in the arena, for a template hole. */
static inline faber_text faber_float_text_f32(faber_arena *arena, float value) {
    char buffer[FABER_F32_TEXT];
    const char *text = faber_f32_text(value, buffer);
    size_t length = strlen(text);
    return faber_text_make(arena, text, length, (int64_t)length);
}

/* Text as a list element or a genus field shows it: the runner's escapes
 * (Rust's debug form: \" \\ \n \t \r, \u{..} for other control bytes, other
 * bytes verbatim). Writes when `out` is not NULL; returns the length either
 * way. */
static inline size_t faber_quote(char *out, faber_text text) {
    const unsigned char *cursor;
    size_t at = 0;
    for (cursor = (const unsigned char *)text; *cursor != 0; cursor++) {
        char escape[8];
        size_t length = 2;
        switch (*cursor) {
        case '"':
            memcpy(escape, "\\\"", 2);
            break;
        case '\\':
            memcpy(escape, "\\\\", 2);
            break;
        case '\n':
            memcpy(escape, "\\n", 2);
            break;
        case '\t':
            memcpy(escape, "\\t", 2);
            break;
        case '\r':
            memcpy(escape, "\\r", 2);
            break;
        default:
            if (*cursor < 0x20 || *cursor == 0x7f) {
                length = (size_t)snprintf(escape, sizeof escape, "\\u{%x}", (unsigned)*cursor);
            } else {
                escape[0] = (char)*cursor;
                length = 1;
            }
            break;
        }
        if (out != NULL) {
            memcpy(out + at, escape, length);
        }
        at += length;
    }
    return at;
}

/* `text` quoted, as a genus field shows it. The quote form is ASCII, so the
 * counts are equal. */
static inline faber_text faber_quoted(faber_arena *arena, faber_text text) {
    size_t length = faber_quote(NULL, text);
    char *buffer = faber_alloc(arena, sizeof(faber_text_header) + length + 3);
    char *out = buffer + sizeof(faber_text_header);
    out[0] = '"';
    faber_quote(out + 1, text);
    out[length + 1] = '"';
    out[length + 2] = '\0';
    return faber_text_seal(buffer, length + 2, (int64_t)(length + 2));
}

/* Stream `text` in quoted display form directly to `out` without arena allocation. */
static inline void faber_fprint_quoted(FILE *out, faber_text text) {
    const unsigned char *cursor;
    fputc('"', out);
    for (cursor = (const unsigned char *)text; *cursor != 0; cursor++) {
        switch (*cursor) {
        case '"':
            fputs("\\\"", out);
            break;
        case '\\':
            fputs("\\\\", out);
            break;
        case '\n':
            fputs("\\n", out);
            break;
        case '\t':
            fputs("\\t", out);
            break;
        case '\r':
            fputs("\\r", out);
            break;
        default:
            if (*cursor < 0x20 || *cursor == 0x7f) {
                fprintf(out, "\\u{%x}", (unsigned)*cursor);
            } else {
                fputc((int)*cursor, out);
            }
            break;
        }
    }
    fputc('"', out);
}
