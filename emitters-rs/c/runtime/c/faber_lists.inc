/* ------------------------------------------------------------------------ */
/* Lists                                                                    */
/* ------------------------------------------------------------------------ */

/* The index check every list read and write shares, with the runner's two
 * trap texts in the runner's order. */
static inline int64_t faber_list_index(faber_i128 index, int64_t length) {
    if (index < 0) {
        faber_trap("expected non-negative integer index");
    }
    if (index >= length) {
        faber_trap("array index out of bounds");
    }
    return (int64_t)index;
}

/* One list family per element kind, from one template so the kinds cannot
 * drift: a list is a pointer to an arena-allocated `faber_list_<name>`, so
 * every bind aliases (semantics R1); growth doubles into a fresh arena
 * buffer. */
/* Generated families may be only partially used by a translation unit. */
#define FABER_LIST_INLINE static inline __attribute__((unused))
#define FABER_LIST_FAMILY(NAME, TYPE, ZERO)                                              \
    typedef struct faber_list_##NAME {                                                  \
        TYPE *items;                                                                    \
        int64_t len;                                                                    \
        int64_t cap;                                                                    \
        bool fixed; /* a bounded list: a push at capacity is an error, not a grow */    \
        /* The set index (FABER_SET): open-addressing slots over the element        \
         * positions. NULL until a set operation builds it, so a plain list never   \
         * carries one, and only the set helpers mutate it; a copy or a sorted      \
         * view starts without it again. */                                         \
        int64_t *set_slots;                                                             \
        size_t set_mask;                                                                \
    } faber_list_##NAME;                                                                \
                                                                                        \
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_new(faber_arena *arena,        \
                                                            int64_t capacity) {         \
        size_t bytes = faber_collection_allocation_size(capacity, sizeof(TYPE));         \
        faber_list_##NAME *list = faber_alloc(arena, sizeof *list);                     \
        list->items = bytes > 0 ? faber_alloc(arena, bytes) : NULL;                     \
        list->len = 0;                                                                  \
        list->cap = capacity;                                                           \
        list->fixed = false;                                                            \
        list->set_slots = NULL;                                                         \
        list->set_mask = 0;                                                             \
        return list;                                                                    \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_new_fixed(faber_arena *arena,  \
                                                                  int64_t capacity) {   \
        faber_list_##NAME *list = faber_list_##NAME##_new(arena, capacity);             \
        int64_t at;                                                                     \
        for (at = 0; at < capacity; at++) {                                             \
            list->items[at] = (ZERO);                                                   \
        }                                                                               \
        list->fixed = true;                                                             \
        return list;                                                                    \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE void faber_list_##NAME##_clear(faber_list_##NAME *list) {             \
        int64_t at;                                                                     \
        if (list->fixed) {                                                              \
            for (at = 0; at < list->cap; at++) {                                        \
                list->items[at] = (ZERO);                                               \
            }                                                                           \
        }                                                                               \
        list->len = 0;                                                                  \
        list->set_slots = NULL;                                                         \
        list->set_mask = 0;                                                             \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_of(                            \
        faber_arena *arena, int64_t count, const TYPE *items) {                         \
        size_t bytes = faber_collection_allocation_size(count, sizeof *items);          \
        faber_list_##NAME *list = faber_list_##NAME##_new(arena, count);                \
        if (bytes > 0) {                                                                \
            memcpy(list->items, items, bytes);                                          \
        }                                                                               \
        list->len = count;                                                              \
        return list;                                                                    \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_of_fixed(                      \
        faber_arena *arena, int64_t count, const TYPE *items) {                         \
        faber_list_##NAME *list = faber_list_##NAME##_of(arena, count, items);          \
        list->fixed = true;                                                             \
        return list;                                                                    \
    }                                                                                   \
                                                                                        \
    /* A bounded literal (`xs: list<T, size N> ← [a, b]`): the carrier reserves     \
     * its whole declared capacity and every spare cell holds the typed zero        \
     * before the live prefix is copied in, so a later push has the capacity the    \
     * type names. */                                                               \
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_of_fixed_capacity(             \
        faber_arena *arena, int64_t count, const TYPE *items, int64_t capacity) {       \
        faber_list_##NAME *list = faber_list_##NAME##_new_fixed(arena, capacity);       \
        if (count > 0) {                                                                \
            memcpy(list->items, items,                                                  \
                   faber_collection_allocation_size(count, sizeof *items));             \
        }                                                                               \
        list->len = count;                                                              \
        return list;                                                                    \
    }                                                                                   \
                                                                                        \
    /* `xs ↦ list<T, size N>`: a copy that carries capacity N, or false when the      \
     * source is longer. The copy is fixed, so a later push at capacity traps. */ \
    FABER_LIST_INLINE bool faber_list_##NAME##_bounded(faber_arena *arena,                 \
                                                   const faber_list_##NAME *list,       \
                                                   int64_t capacity,                    \
                                                   faber_list_##NAME **out) {           \
        size_t bytes = faber_collection_allocation_size(list->len, sizeof *list->items);\
        faber_list_##NAME *copy;                                                        \
        if (list->len > capacity) {                                                     \
            return false;                                                               \
        }                                                                               \
        copy = faber_list_##NAME##_new_fixed(arena, capacity);                          \
        if (bytes > 0) {                                                                \
            memcpy(copy->items, list->items, bytes);                                    \
        }                                                                               \
        copy->len = list->len;                                                          \
        *out = copy;                                                                    \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    /* The `copy` marker (R7): a fresh array, never the source's. An element   \
     * that is itself a pointer (text) is immutable, so sharing it is a copy. */\
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_copy(                          \
        faber_arena *arena, const faber_list_##NAME *list) {                            \
        return faber_list_##NAME##_of(arena, list->len, list->items);                   \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE void faber_list_##NAME##_push(faber_arena *arena,                     \
                                                faber_list_##NAME *list, TYPE item) {   \
        if (list->len == list->cap) {                                                   \
            int64_t capacity;                                                           \
            size_t bytes;                                                               \
            if (list->fixed) {                                                          \
                faber_trap("bounded collection push at capacity");                      \
            }                                                                           \
            capacity = faber_collection_next_capacity(list->cap);                       \
            bytes = faber_collection_allocation_size(capacity, sizeof(TYPE));           \
            TYPE *items = faber_alloc(arena, bytes);                                    \
            if (list->len > 0) {                                                        \
                memcpy(items, list->items,                                              \
                       faber_collection_allocation_size(list->len, sizeof *items));     \
            }                                                                           \
            list->items = items;                                                        \
            list->cap = capacity;                                                       \
        }                                                                               \
        list->items[list->len++] = item;                                                \
    }                                                                                   \
                                                                                        \
    /* `[1, spread xs, 4]`: append every element of `other` in order. A                 \
     * growable list reserves once and copies in bulk; a bounded list keeps            \
     * the per-element pushes so the at-capacity trap fires exactly where it           \
     * always did. Reading `other`'s items before any growth makes a spread            \
     * of a list into itself duplicate the elements (the per-element form              \
     * could walk a growing list forever). */                                          \
    FABER_LIST_INLINE void faber_list_##NAME##_push_all(faber_arena *arena,                 \
                                                    faber_list_##NAME *list,            \
                                                    const faber_list_##NAME *other) {   \
        int64_t count = other->len;                                                     \
        const TYPE *from = other->items;                                                \
        int64_t at;                                                                     \
        if (!list->fixed && count > 0) {                                                \
            int64_t total;                                                              \
            if (count > INT64_MAX - list->len) {                                        \
                faber_trap("collection capacity overflow");                             \
            }                                                                           \
            total = list->len + count;                                                  \
            if (total > list->cap) {                                                    \
                int64_t capacity = faber_collection_next_capacity(total - 1);           \
                TYPE *items = faber_alloc(                                              \
                    arena, faber_collection_allocation_size(capacity, sizeof(TYPE)));   \
                if (list->len > 0) {                                                    \
                    memcpy(items, list->items,                                          \
                           faber_collection_allocation_size(list->len, sizeof(TYPE)));  \
                }                                                                       \
                memcpy(items + list->len, from,                                         \
                       faber_collection_allocation_size(count, sizeof(TYPE)));          \
                list->items = items;                                                    \
                list->cap = capacity;                                                   \
            } else {                                                                    \
                memcpy(list->items + list->len, from,                                   \
                       faber_collection_allocation_size(count, sizeof(TYPE)));          \
            }                                                                           \
            list->len = total;                                                          \
            return;                                                                     \
        }                                                                               \
        for (at = 0; at < other->len; at++) {                                           \
            faber_list_##NAME##_push(arena, list, other->items[at]);                    \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE TYPE faber_list_##NAME##_at(const faber_list_##NAME *list,            \
                                              faber_i128 index) {                       \
        return list->items[faber_list_index(index, list->len)];                         \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE void faber_list_##NAME##_set(faber_list_##NAME *list, faber_i128 index, \
                                               TYPE item) {                             \
        list->items[faber_list_index(index, list->len)] = item;                         \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE void faber_list_##NAME##_push_fixed(faber_list_##NAME *list,      \
                                                          TYPE item) {                  \
        if (list->len == list->cap) {                                                   \
            faber_trap("bounded collection push at capacity");                          \
        }                                                                               \
        list->items[list->len++] = item;                                                \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE void faber_list_##NAME##_push_all_fixed(                          \
        faber_list_##NAME *list, const faber_list_##NAME *other) {                      \
        int64_t at;                                                                     \
        for (at = 0; at < other->len; at++) {                                           \
            faber_list_##NAME##_push_fixed(list, other->items[at]);                     \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_init_fixed(                \
        faber_list_##NAME *list, TYPE *storage, int64_t capacity,                       \
        int64_t count, const TYPE *items) {                                             \
        int64_t at;                                                                     \
        if (count < 0 || capacity < 0 || count > capacity) {                            \
            faber_trap("bounded collection push at capacity");                          \
        }                                                                               \
        list->items = capacity > 0 ? storage : NULL;                                    \
        list->len = count;                                                              \
        list->cap = capacity;                                                           \
        list->fixed = true;                                                             \
        list->set_slots = NULL;                                                         \
        list->set_mask = 0;                                                             \
        if (count > 0) {                                                                \
            memcpy(list->items, items,                                                  \
                   faber_collection_allocation_size(count, sizeof *items));             \
        }                                                                               \
        for (at = count; at < capacity; at++) {                                         \
            list->items[at] = (ZERO);                                                   \
        }                                                                               \
        return list;                                                                    \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE faber_list_##NAME *faber_list_##NAME##_copy_into_fixed(           \
        faber_list_##NAME *dst, TYPE *storage, int64_t capacity,                        \
        const faber_list_##NAME *src) {                                                 \
        return faber_list_##NAME##_init_fixed(dst, storage, capacity, src->len,         \
                                              src->items);                              \
    }                                                                                   \
                                                                                        \
    FABER_LIST_INLINE bool faber_list_##NAME##_bounded_into(                            \
        faber_list_##NAME *dst, TYPE *storage, int64_t capacity,                        \
        const faber_list_##NAME *src, faber_list_##NAME **out) {                        \
        if (src->len > capacity) {                                                      \
            return false;                                                               \
        }                                                                               \
        *out = faber_list_##NAME##_init_fixed(dst, storage, capacity, src->len,         \
                                              src->items);                              \
        return true;                                                                    \
    }

/* Pointer-valued lists use NULL for an absent optional payload. */
#define FABER_LIST_POINTER_GET(NAME, TYPE)                                               \
    FABER_LIST_INLINE bool faber_list_##NAME##_get(                                     \
        const faber_list_##NAME *list, faber_i128 index, TYPE *out) {                    \
        if (index < 0 || index >= list->len) {                                           \
            return false;                                                                \
        }                                                                                \
        *out = list->items[index];                                                       \
        return true;                                                                     \
    }

FABER_LIST_FAMILY(i64, int64_t, 0)
/* Optional signed integers retain the presence bit as part of each element. */
FABER_LIST_FAMILY(opt_i64, faber_opt_i64, ((faber_opt_i64){0}))
/* Optional cells are already optional values: get preserves the stored
 * carrier and reports only whether the list index exists. */
static inline bool faber_list_opt_i64_get(const faber_list_opt_i64 *list,
                                          faber_i128 index,
                                          faber_opt_i64 *out) {
    if (index < 0 || index >= list->len) {
        return false;
    }
    *out = list->items[index];
    return true;
}
FABER_LIST_FAMILY(text, faber_text, faber_text_empty.s)
FABER_LIST_FAMILY(bool, bool, false)
FABER_LIST_FAMILY(f64, double, 0.0)
FABER_LIST_FAMILY(f32, float, 0.0)
/* d64 list cells preserve the exact fixed-scale decimal carrier. */
FABER_LIST_FAMILY(d64, faber_dec, ((faber_dec){0}))
/* Raw bits have their own ABI families: they must not alias the `uN`
 * modular-word family even though both use the same unsigned C cell. */
FABER_LIST_FAMILY(b8, uint8_t, 0)
FABER_LIST_FAMILY(b16, uint16_t, 0)
FABER_LIST_FAMILY(b32, uint32_t, 0)
FABER_LIST_FAMILY(b64, uint64_t, 0)
/* `list<wrapping<W>>` (modular words): the stored cell is the plain width,
 * written only through the modular store and read widened by the emitter. */
FABER_LIST_FAMILY(i8, int8_t, 0)
FABER_LIST_FAMILY(i16, int16_t, 0)
FABER_LIST_FAMILY(i32, int32_t, 0)
FABER_LIST_FAMILY(u8, uint8_t, 0)
FABER_LIST_FAMILY(u16, uint16_t, 0)
FABER_LIST_FAMILY(u32, uint32_t, 0)
FABER_LIST_FAMILY(u64, uint64_t, 0)

/* A list of raw b8 cells is a byte view of a list at another fixed width.
 * `faber_bits_to_bytes` copies the elements in their host memory order;
 * `faber_bits_from_bytes` writes each multi-byte element in the requested
 * wire order. */
static inline faber_list_b8 *faber_bits_to_bytes(faber_arena *arena, const void *items,
                                                 int64_t len, size_t elem_bytes) {
    faber_list_b8 *bytes;
    int64_t count;
    if (len < 0 || elem_bytes == 0 ||
        (len > 0 && (uint64_t)elem_bytes > (uint64_t)INT64_MAX / (uint64_t)len)) {
        faber_trap("collection capacity overflow");
    }
    count = len == 0 ? 0 : len * (int64_t)elem_bytes;
    bytes = faber_list_b8_new(arena, count);
    if (count > 0) {
        memcpy(bytes->items, items, (size_t)count);
    }
    bytes->len = count;
    return bytes;
}

static inline faber_list_b8 *faber_bits_from_bytes(faber_arena *arena, const void *items,
                                                   int64_t len, size_t elem_bytes, bool be) {
    faber_list_b8 *bytes = faber_bits_to_bytes(arena, items, len, elem_bytes);
    const uint16_t one = 1;
    const bool host_little = *(const unsigned char *)&one == 1;
    if (be == host_little) {
        int64_t at;
        for (at = 0; at < len; ++at) {
            size_t left = (size_t)at * elem_bytes;
            size_t right = left + elem_bytes - 1;
            while (left < right) {
                uint8_t byte = bytes->items[left];
                bytes->items[left++] = bytes->items[right];
                bytes->items[right--] = byte;
            }
        }
    }
    return bytes;
}

#define FABER_BYTES_DECODE(NAME, TYPE, WIDTH)                                           \
    static inline faber_list_##NAME *faber_bytes_to_##NAME(                            \
        faber_arena *arena, const faber_list_b8 *bytes, bool be) {                      \
        int64_t count;                                                                  \
        int64_t at;                                                                     \
        faber_list_##NAME *values;                                                      \
        if (bytes->len % (WIDTH) != 0) {                                                \
            faber_trap("bits list length mismatch");                                  \
        }                                                                               \
        count = bytes->len / (WIDTH);                                                   \
        values = faber_list_##NAME##_new(arena, count);                                \
        for (at = 0; at < count; ++at) {                                               \
            uint64_t value = 0;                                                        \
            size_t byte;                                                               \
            for (byte = 0; byte < (WIDTH); ++byte) {                                   \
                size_t shift = be ? (size_t)((WIDTH) - 1 - byte) : byte;               \
                value |= (uint64_t)bytes->items[(size_t)at * (WIDTH) + byte]           \
                         << (shift * 8);                                                \
            }                                                                           \
            values->items[at] = (TYPE)value;                                           \
        }                                                                               \
        values->len = count;                                                           \
        return values;                                                                 \
    }

FABER_BYTES_DECODE(u16, uint16_t, 2)
FABER_BYTES_DECODE(u32, uint32_t, 4)
FABER_BYTES_DECODE(u64, uint64_t, 8)
FABER_BYTES_DECODE(b16, uint16_t, 2)
FABER_BYTES_DECODE(b32, uint32_t, 4)
FABER_BYTES_DECODE(b64, uint64_t, 8)
#undef FABER_BYTES_DECODE

/* How a list shows, as the runner prints it: `[1, 2]`, `["a", "b"]`,
 * `[true, false]` in the module's display tokens. */
/* `main args xs`: the arguments after the program name. The strings are the
 * process's own and live as long as it does. */
static inline faber_list_text *faber_argv_text(faber_arena *arena, int argc, char **argv) {
    faber_list_text *list = faber_list_text_new(arena, argc > 1 ? (int64_t)argc - 1 : 0);
    for (int index = 1; index < argc; index++) {
        /* A command-line word becomes a real text: copied into the arena,
         * with its counts. */
        faber_list_text_push(arena, list,
                             faber_text_copy(arena, argv[index], strlen(argv[index])));
    }
    return list;
}

static inline faber_text faber_list_i64_show(faber_arena *arena, const faber_list_i64 *list) {
    size_t capacity = faber_collection_size_add(
        3, faber_collection_size_mul(faber_collection_count_size(list->len), 22));
    char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) + sizeof(faber_text_header);
    size_t at = 0;
    int64_t index;
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        at += (size_t)snprintf(out + at, capacity - at, "%" PRId64, list->items[index]);
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

static inline faber_text faber_list_opt_i64_show(faber_arena *arena,
                                                  const faber_list_opt_i64 *list,
                                                  faber_text none) {
    size_t none_length = strlen(none);
    size_t item_width = none_length > 20 ? none_length : 20;
    size_t capacity = faber_collection_size_add(
        3, faber_collection_size_mul(faber_collection_count_size(list->len), item_width + 2));
    char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) +
                sizeof(faber_text_header);
    size_t at = 0;
    int64_t index;
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        if (list->items[index].has) {
            at += (size_t)snprintf(out + at, capacity - at, "%" PRId64,
                                   list->items[index].value);
        } else {
            memcpy(out + at, none, none_length);
            at += none_length;
        }
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

static inline faber_text faber_list_text_show(faber_arena *arena, const faber_list_text *list) {
    size_t total = 3;
    char *out;
    size_t at = 0;
    int64_t index;
    for (index = 0; index < list->len; index++) {
        total = faber_collection_size_add(
            total, faber_collection_size_add(faber_quote(NULL, list->items[index]), 4));
    }
    out = (char *)faber_alloc(arena, sizeof(faber_text_header) + total) + sizeof(faber_text_header);
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        out[at++] = '"';
        at += faber_quote(out + at, list->items[index]);
        out[at++] = '"';
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

static inline faber_text faber_list_bool_show(faber_arena *arena, const faber_list_bool *list,
                                              faber_text yes, faber_text no) {
    size_t yes_length = strlen(yes);
    size_t no_length = strlen(no);
    size_t width = yes_length > no_length ? yes_length : no_length;
    size_t capacity = faber_collection_size_add(
        3, faber_collection_size_mul(faber_collection_count_size(list->len),
                                     faber_collection_size_add(width, 2)));
    char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) + sizeof(faber_text_header);
    size_t at = 0;
    int64_t index;
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        faber_text word = list->items[index] ? yes : no;
        size_t length = list->items[index] ? yes_length : no_length;
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        memcpy(out + at, word, length);
        at += length;
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

static inline faber_text faber_list_d64_show(faber_arena *arena,
                                              const faber_list_d64 *list) {
    size_t capacity = faber_collection_size_add(
        3, faber_collection_size_mul(faber_collection_count_size(list->len), 52));
    char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) +
                sizeof(faber_text_header);
    size_t at = 0;
    int64_t index;
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        char buffer[48];
        const char *text = faber_dec_text_into(list->items[index], buffer);
        size_t length = strlen(text);
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        memcpy(out + at, text, length);
        at += length;
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

static inline faber_text faber_list_f64_show(faber_arena *arena, const faber_list_f64 *list) {
    size_t capacity = faber_collection_size_add(
        3, faber_collection_size_mul(faber_collection_count_size(list->len), FABER_F64_TEXT + 2));
    char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) + sizeof(faber_text_header);
    size_t at = 0;
    int64_t index;
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        char buffer[FABER_F64_TEXT];
        const char *text = faber_f64_text(list->items[index], buffer);
        size_t length = strlen(text);
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        memcpy(out + at, text, length);
        at += length;
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

static inline faber_text faber_list_f32_show(faber_arena *arena, const faber_list_f32 *list) {
    size_t capacity = faber_collection_size_add(
        3, faber_collection_size_mul(faber_collection_count_size(list->len), FABER_F32_TEXT + 2));
    char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) + sizeof(faber_text_header);
    size_t at = 0;
    int64_t index;
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        char buffer[FABER_F32_TEXT];
        const char *text = faber_f32_text(list->items[index], buffer);
        size_t length = strlen(text);
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        memcpy(out + at, text, length);
        at += length;
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

/* A lifted f32 list operation is represented by f32 lanes but the runner
 * displays that operation's list through its promoted float carrier. */
static inline faber_text faber_list_f32_show_as_float(faber_arena *arena,
                                                      const faber_list_f32 *list) {
    size_t capacity = faber_collection_size_add(
        3, faber_collection_size_mul(faber_collection_count_size(list->len), FABER_F64_TEXT + 2));
    char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) + sizeof(faber_text_header);
    size_t at = 0;
    int64_t index;
    out[at++] = '[';
    for (index = 0; index < list->len; index++) {
        char buffer[FABER_F64_TEXT];
        const char *text = faber_f64_text((double)list->items[index], buffer);
        size_t length = strlen(text);
        if (index > 0) {
            out[at++] = ',';
            out[at++] = ' ';
        }
        memcpy(out + at, text, length);
        at += length;
    }
    out[at++] = ']';
    out[at] = '\0';
    return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);
}

/* A `list<wrapping<W>>` shows each element as its width prints: signed and
 * unsigned decimal, no arithmetic on the element (the stored value is
 * already reduced). */
#define FABER_LIST_WORD_SHOW(NAME, TYPE, CAST, FMT)                                     \
    static inline faber_text faber_list_##NAME##_show(faber_arena *arena,                \
                                                      const faber_list_##NAME *list) {  \
        size_t capacity = faber_collection_size_add(                                    \
            3, faber_collection_size_mul(faber_collection_count_size(list->len), 22));  \
        char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) + sizeof(faber_text_header);                                       \
        size_t at = 0;                                                                  \
        int64_t index;                                                                  \
        out[at++] = '[';                                                                \
        for (index = 0; index < list->len; index++) {                                   \
            if (index > 0) {                                                            \
                out[at++] = ',';                                                        \
                out[at++] = ' ';                                                        \
            }                                                                           \
            at += (size_t)snprintf(out + at, capacity - at, FMT,                        \
                                   CAST list->items[index]);                            \
        }                                                                               \
        out[at++] = ']';                                                                \
        out[at] = '\0';                                                                 \
        return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);       \
    }

FABER_LIST_WORD_SHOW(i8, int8_t, (int64_t), "%" PRId64)
FABER_LIST_WORD_SHOW(i16, int16_t, (int64_t), "%" PRId64)
FABER_LIST_WORD_SHOW(i32, int32_t, (int64_t), "%" PRId64)
FABER_LIST_WORD_SHOW(u8, uint8_t, (uint64_t), "%" PRIu64)
FABER_LIST_WORD_SHOW(u16, uint16_t, (uint64_t), "%" PRIu64)
FABER_LIST_WORD_SHOW(u32, uint32_t, (uint64_t), "%" PRIu64)
FABER_LIST_WORD_SHOW(u64, uint64_t, (uint64_t), "%" PRIu64)

/* Raw bits show as a fixed-width lowercase hex pattern, not a number. DIGITS
 * carries both the width and its matching inttypes format (`"2" PRIx8`). */
#define FABER_LIST_BITS_SHOW(NAME, TYPE, DIGITS)                                        \
    static inline faber_text faber_list_##NAME##_show(faber_arena *arena,                \
                                                      const faber_list_##NAME *list) {  \
        size_t capacity = faber_collection_size_add(                                    \
            3, faber_collection_size_mul(faber_collection_count_size(list->len), 20));  \
        char *out = (char *)faber_alloc(arena, sizeof(faber_text_header) + capacity) +   \
                    sizeof(faber_text_header);                                           \
        size_t at = 0;                                                                  \
        int64_t index;                                                                  \
        out[at++] = '[';                                                                \
        for (index = 0; index < list->len; index++) {                                   \
            if (index > 0) {                                                            \
                out[at++] = ',';                                                        \
                out[at++] = ' ';                                                        \
            }                                                                           \
            at += (size_t)snprintf(out + at, capacity - at, "0x%0" DIGITS,             \
                                   (TYPE)list->items[index]);                            \
        }                                                                               \
        out[at++] = ']';                                                                \
        out[at] = '\0';                                                               \
        return faber_text_seal(out - sizeof(faber_text_header), at, (int64_t)at);       \
    }

FABER_LIST_BITS_SHOW(b8, uint8_t, "2" PRIx8)
FABER_LIST_BITS_SHOW(b16, uint16_t, "4" PRIx16)
FABER_LIST_BITS_SHOW(b32, uint32_t, "8" PRIx32)
FABER_LIST_BITS_SHOW(b64, uint64_t, "16" PRIx64)

/* Arena-free streaming list display directly to a FILE stream (`stdout`/`stderr`). */
static inline void faber_list_i64_fprint(FILE *out, const faber_list_i64 *list) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        if (index > 0) {
            fputs(", ", out);
        }
        fprintf(out, "%" PRId64, list->items[index]);
    }
    fputc(']', out);
}

static inline void faber_list_opt_i64_fprint(FILE *out, const faber_list_opt_i64 *list,
                                             faber_text none) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        if (index > 0) {
            fputs(", ", out);
        }
        if (list->items[index].has) {
            fprintf(out, "%" PRId64, list->items[index].value);
        } else {
            fputs(none, out);
        }
    }
    fputc(']', out);
}

static inline void faber_list_text_fprint(FILE *out, const faber_list_text *list) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        if (index > 0) {
            fputs(", ", out);
        }
        faber_fprint_quoted(out, list->items[index]);
    }
    fputc(']', out);
}

static inline void faber_list_bool_fprint(FILE *out, const faber_list_bool *list,
                                          faber_text yes, faber_text no) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        if (index > 0) {
            fputs(", ", out);
        }
        fputs(list->items[index] ? yes : no, out);
    }
    fputc(']', out);
}

static inline void faber_list_d64_fprint(FILE *out, const faber_list_d64 *list) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        char buffer[48];
        if (index > 0) {
            fputs(", ", out);
        }
        fputs(faber_dec_text_into(list->items[index], buffer), out);
    }
    fputc(']', out);
}

static inline void faber_list_f64_fprint(FILE *out, const faber_list_f64 *list) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        char buffer[FABER_F64_TEXT];
        if (index > 0) {
            fputs(", ", out);
        }
        fputs(faber_f64_text(list->items[index], buffer), out);
    }
    fputc(']', out);
}

static inline void faber_list_f32_fprint(FILE *out, const faber_list_f32 *list) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        char buffer[FABER_F32_TEXT];
        if (index > 0) {
            fputs(", ", out);
        }
        fputs(faber_f32_text(list->items[index], buffer), out);
    }
    fputc(']', out);
}

static inline void faber_list_f32_fprint_as_float(FILE *out, const faber_list_f32 *list) {
    int64_t index;
    fputc('[', out);
    for (index = 0; index < list->len; index++) {
        char buffer[FABER_F64_TEXT];
        if (index > 0) {
            fputs(", ", out);
        }
        fputs(faber_f64_text((double)list->items[index], buffer), out);
    }
    fputc(']', out);
}

#define FABER_LIST_WORD_FPRINT(NAME, CAST, FMT)                                         \
    static inline void faber_list_##NAME##_fprint(FILE *out,                            \
                                                  const faber_list_##NAME *list) {      \
        int64_t index;                                                                  \
        fputc('[', out);                                                                \
        for (index = 0; index < list->len; index++) {                                   \
            if (index > 0) {                                                            \
                fputs(", ", out);                                                       \
            }                                                                           \
            fprintf(out, FMT, CAST list->items[index]);                                 \
        }                                                                               \
        fputc(']', out);                                                                \
    }

FABER_LIST_WORD_FPRINT(i8, (int64_t), "%" PRId64)
FABER_LIST_WORD_FPRINT(i16, (int64_t), "%" PRId64)
FABER_LIST_WORD_FPRINT(i32, (int64_t), "%" PRId64)
FABER_LIST_WORD_FPRINT(u8, (uint64_t), "%" PRIu64)
FABER_LIST_WORD_FPRINT(u16, (uint64_t), "%" PRIu64)
FABER_LIST_WORD_FPRINT(u32, (uint64_t), "%" PRIu64)
FABER_LIST_WORD_FPRINT(u64, (uint64_t), "%" PRIu64)
#undef FABER_LIST_WORD_FPRINT

#define FABER_LIST_BITS_FPRINT(NAME, TYPE, DIGITS)                                      \
    static inline void faber_list_##NAME##_fprint(FILE *out,                            \
                                                  const faber_list_##NAME *list) {      \
        int64_t index;                                                                  \
        fputc('[', out);                                                                \
        for (index = 0; index < list->len; index++) {                                   \
            if (index > 0) {                                                            \
                fputs(", ", out);                                                       \
            }                                                                           \
            fprintf(out, "0x%0" DIGITS, (TYPE)list->items[index]);                      \
        }                                                                               \
        fputc(']', out);                                                                \
    }

FABER_LIST_BITS_FPRINT(b8, uint8_t, "2" PRIx8)
FABER_LIST_BITS_FPRINT(b16, uint16_t, "4" PRIx16)
FABER_LIST_BITS_FPRINT(b32, uint32_t, "8" PRIx32)
FABER_LIST_BITS_FPRINT(b64, uint64_t, "16" PRIx64)
#undef FABER_LIST_BITS_FPRINT
