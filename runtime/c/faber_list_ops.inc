/* ------------------------------------------------------------------------ */
/* List operations beyond the family: queries, copies, ends, ordering       */
/* ------------------------------------------------------------------------ */

/* IEEE 754 totalOrder as a signed key: -0.0 sorts before +0.0, NaNs at the
 * ends, as the runner's float sort orders them. */
static inline int64_t faber_f64_total_key(double value) {
    int64_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits ^ (int64_t)((uint64_t)(bits >> 63) >> 1);
}

static inline int32_t faber_f32_total_key(float value) {
    int32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits ^ (int32_t)((uint32_t)(bits >> 31) >> 1);
}

#define FABER_LIST_EQ_SCALAR(a, b) ((a) == (b))
#define FABER_LIST_LT_SCALAR(a, b) ((a) < (b))
#define FABER_LIST_EQ_TEXT(a, b) (strcmp((a), (b)) == 0)
#define FABER_LIST_LT_TEXT(a, b) (strcmp((a), (b)) < 0)
#define FABER_LIST_EQ_D64(a, b) (faber_dec_cmp((a), (b)) == 0)
#define FABER_LIST_LT_D64(a, b) (faber_dec_cmp((a), (b)) < 0)
#define FABER_LIST_LT_F64(a, b) (faber_f64_total_key(a) < faber_f64_total_key(b))
#define FABER_LIST_LT_F32(a, b) (faber_f32_total_key(a) < faber_f32_total_key(b))

#define FABER_LIST_QSORT(LIST, COMPARE)                                                 \
    qsort((LIST)->items, (size_t)(LIST)->len, sizeof *(LIST)->items, COMPARE)

/* Stable byte passes on the sign-bit-flipped key give signed ascending order.
 * Keep insertion sort for tiny slices, where allocating a buffer costs more. */
static inline void faber_list_i64_sort_items(int64_t *items, int64_t len) {
    if (len <= 16) {
        for (int64_t at = 1; at < len; at++) {
            int64_t item = items[at];
            int64_t position = at;
            while (position > 0 && item < items[position - 1]) {
                items[position] = items[position - 1];
                position--;
            }
            items[position] = item;
        }
        return;
    }
    if ((uint64_t)len > SIZE_MAX / sizeof *items) {
        faber_trap("collection allocation size overflow");
    }
    size_t count = (size_t)len;
    int64_t *buffer = malloc(count * sizeof *buffer);
    if (buffer == NULL) {
        faber_trap("out of memory");
    }
    int64_t *from = items;
    int64_t *to = buffer;
    for (unsigned int pass = 0; pass < 8; pass++) {
        size_t offsets[256] = {0};
        unsigned int shift = pass * 8;
        for (size_t i = 0; i < count; i++) {
            uint64_t key = (uint64_t)from[i] ^ (UINT64_C(1) << 63);
            offsets[(key >> shift) & 255]++;
        }
        size_t sum = 0;
        for (size_t bucket = 0; bucket < 256; bucket++) {
            size_t n = offsets[bucket];
            offsets[bucket] = sum;
            sum += n;
        }
        for (size_t i = 0; i < count; i++) {
            uint64_t key = (uint64_t)from[i] ^ (UINT64_C(1) << 63);
            to[offsets[(key >> shift) & 255]++] = from[i];
        }
        int64_t *swap = from;
        from = to;
        to = swap;
    }
    free(buffer);
}

#define FABER_LIST_I64_SORT(LIST, COMPARE)                                              \
    faber_list_i64_sort_items((LIST)->items, (LIST)->len)

/* Keyed sort expressions: `faber_sort_order_<key>` returns a malloc'd stable
 * permutation of 0..len-1 ordered by the cached keys, which the caller reads
 * and then frees. A bottom-up merge sort keeps ties in source order in either
 * direction: an element from the right run goes first only when its key
 * strictly precedes the left run's, so descending order is not a reversal. */
#define FABER_SORT_BEFORE_I64(a, b, descending) ((descending) ? (a) > (b) : (a) < (b))
#define FABER_SORT_BEFORE_TEXT(a, b, descending)                                         \
    ((descending) ? strcmp((a), (b)) > 0 : strcmp((a), (b)) < 0)

#define FABER_SORT_ORDER_FAMILY(NAME, KEYTYPE, BEFORE)                                   \
    static inline int64_t *faber_sort_order_##NAME(const KEYTYPE *keys, int64_t len,     \
                                                   bool descending) {                    \
        size_t count = len > 0 ? (size_t)len : 1;                                        \
        if (count > SIZE_MAX / (2 * sizeof(int64_t))) {                                  \
            faber_trap("collection allocation size overflow");                           \
        }                                                                                \
        int64_t *order = malloc(count * 2 * sizeof *order);                              \
        if (order == NULL) {                                                             \
            faber_trap("out of memory");                                                 \
        }                                                                                \
        int64_t *from = order;                                                           \
        int64_t *to = order + count;                                                     \
        for (int64_t at = 0; at < len; at++) {                                           \
            from[at] = at;                                                               \
        }                                                                                \
        for (int64_t width = 1; width < len; width *= 2) {                               \
            for (int64_t low = 0; low < len; low += 2 * width) {                         \
                int64_t mid = len - low > width ? low + width : len;                     \
                int64_t high = len - mid > width ? mid + width : len;                    \
                int64_t left = low;                                                      \
                int64_t right = mid;                                                     \
                int64_t out = low;                                                       \
                while (left < mid && right < high) {                                     \
                    if (BEFORE(keys[from[right]], keys[from[left]], descending)) {       \
                        to[out++] = from[right++];                                       \
                    } else {                                                             \
                        to[out++] = from[left++];                                        \
                    }                                                                    \
                }                                                                        \
                while (left < mid) {                                                     \
                    to[out++] = from[left++];                                            \
                }                                                                        \
                while (right < high) {                                                   \
                    to[out++] = from[right++];                                           \
                }                                                                        \
            }                                                                            \
            int64_t *swap = from;                                                        \
            from = to;                                                                   \
            to = swap;                                                                   \
        }                                                                                \
        if (from != order) {                                                             \
            memcpy(order, from, (size_t)len * sizeof *order);                            \
        }                                                                                \
        return order;                                                                    \
    }

FABER_SORT_ORDER_FAMILY(i64, int64_t, FABER_SORT_BEFORE_I64)
FABER_SORT_ORDER_FAMILY(text, faber_text, FABER_SORT_BEFORE_TEXT)

/* A key buffer for `len` cached sort keys; never NULL, so a zero length is safe. */
static inline void *faber_sort_keys(int64_t len, size_t width) {
    size_t count = len > 0 ? (size_t)len : 1;
    if (count > SIZE_MAX / width) {
        faber_trap("collection allocation size overflow");
    }
    void *keys = malloc(count * width);
    if (keys == NULL) {
        faber_trap("out of memory");
    }
    return keys;
}

#define FABER_LIST_OPS(NAME, TYPE, EQ, LT, ZERO, SORT)                                  \
    /* `xs.get(i)` / `first` / `last`: false when there is no such element. */          \
    static inline bool faber_list_##NAME##_get(const faber_list_##NAME *list,           \
                                               faber_i128 index, TYPE *out) {           \
        if (index < 0 || index >= list->len) {                                          \
            return false;                                                               \
        }                                                                               \
        *out = list->items[index];                                                      \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    static inline bool faber_list_##NAME##_contains(const faber_list_##NAME *list,      \
                                                    TYPE item) {                        \
        int64_t at;                                                                     \
        for (at = 0; at < list->len; at++) {                                            \
            if (EQ(list->items[at], item)) {                                            \
                return true;                                                            \
            }                                                                           \
        }                                                                               \
        return false;                                                                   \
    }                                                                                   \
                                                                                        \
    /* A new growable list of `count` items starting at `from`. */                      \
    static inline faber_list_##NAME *faber_list_##NAME##_range(                         \
        faber_arena *arena, const faber_list_##NAME *list, int64_t from, int64_t count) {\
        if (count == 0) {                                                               \
            return faber_list_##NAME##_new(arena, 0);                                   \
        }                                                                               \
        return faber_list_##NAME##_of(arena, count, list->items + from);                \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_list_##NAME##_slice(                         \
        faber_arena *arena, const faber_list_##NAME *list, faber_i128 from,             \
        faber_i128 to) {                                                                \
        if (from < 0 || to < 0) {                                                       \
            faber_trap("expected non-negative integer index");                          \
        }                                                                               \
        if (to > list->len) {                                                           \
            to = list->len;                                                             \
        }                                                                               \
        if (from >= to) {                                                               \
            return faber_list_##NAME##_new(arena, 0);                                   \
        }                                                                               \
        return faber_list_##NAME##_range(arena, list, (int64_t)from, (int64_t)(to - from));\
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_list_##NAME##_take_last(                     \
        faber_arena *arena, const faber_list_##NAME *list, faber_i128 count) {          \
        if (count < 0) {                                                                \
            faber_trap("expected non-negative integer index");                          \
        }                                                                               \
        return faber_list_##NAME##_slice(arena, list,                                   \
                                         count > list->len ? 0 : list->len - count,     \
                                         list->len);                                    \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_list_##NAME##_added(                         \
        faber_arena *arena, const faber_list_##NAME *list, TYPE item) {                 \
        int64_t length = faber_collection_next_length(list->len);                       \
        faber_list_##NAME *out = faber_list_##NAME##_new(arena, length);                \
        if (list->len > 0) {                                                            \
            memcpy(out->items, list->items,                                             \
                   faber_collection_allocation_size(list->len, sizeof *list->items));  \
        }                                                                               \
        out->items[list->len] = item;                                                   \
        out->len = length;                                                              \
        return out;                                                                     \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_list_##NAME##_inverted(                      \
        faber_arena *arena, const faber_list_##NAME *list) {                            \
        faber_list_##NAME *out = faber_list_##NAME##_new(arena, list->len);             \
        int64_t at;                                                                     \
        for (at = 0; at < list->len; at++) {                                            \
            out->items[at] = list->items[list->len - 1 - at];                           \
        }                                                                               \
        out->len = list->len;                                                           \
        return out;                                                                     \
    }                                                                                   \
                                                                                        \
    static inline void faber_list_##NAME##_reverse(faber_list_##NAME *list) {           \
        int64_t low = 0;                                                                \
        int64_t high = list->len - 1;                                                   \
        for (; low < high; low++, high--) {                                             \
            TYPE swap = list->items[low];                                               \
            list->items[low] = list->items[high];                                       \
            list->items[high] = swap;                                                   \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    static inline int faber_list_##NAME##_compare(const void *left, const void *right) {\
        TYPE x = *(const TYPE *)left;                                                   \
        TYPE y = *(const TYPE *)right;                                                  \
        return LT(x, y) ? -1 : LT(y, x) ? 1 : 0;                                        \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_list_##NAME##_sorted(                        \
        faber_arena *arena, const faber_list_##NAME *list) {                            \
        faber_list_##NAME *out = faber_list_##NAME##_range(arena, list, 0, list->len);  \
        if (out->len > 1) {                                                             \
            SORT(out, faber_list_##NAME##_compare);                                     \
        }                                                                               \
        return out;                                                                     \
    }                                                                                   \
                                                                                        \
    /* `ordina` sorts in place, where `ordinata` yields a new list. */                   \
    static inline void faber_list_##NAME##_sort(faber_list_##NAME *list) {              \
        if (list->len > 1) {                                                            \
            SORT(list, faber_list_##NAME##_compare);                                    \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    /* `remove_first` / `remove_last`: take an end off, false when empty. */            \
    static inline bool faber_list_##NAME##_remove_first(faber_list_##NAME *list,        \
                                                        TYPE *out) {                    \
        if (list->len == 0) {                                                           \
            return false;                                                               \
        }                                                                               \
        *out = list->items[0];                                                          \
        memmove(list->items, list->items + 1, (size_t)(list->len - 1) * sizeof *list->items);\
        list->len--;                                                                    \
        if (list->fixed) {                                                              \
            list->items[list->len] = (ZERO);                                            \
        }                                                                               \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    static inline bool faber_list_##NAME##_remove_last(faber_list_##NAME *list,         \
                                                       TYPE *out) {                     \
        if (list->len == 0) {                                                           \
            return false;                                                               \
        }                                                                               \
        *out = list->items[--list->len];                                                \
        if (list->fixed) {                                                              \
            list->items[list->len] = (ZERO);                                            \
        }                                                                               \
        return true;                                                                    \
    }

FABER_LIST_OPS(i64, int64_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_I64_SORT)
FABER_LIST_OPS(text, faber_text, FABER_LIST_EQ_TEXT, FABER_LIST_LT_TEXT, faber_text_empty.s, FABER_LIST_QSORT)
FABER_LIST_OPS(bool, bool, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, false, FABER_LIST_QSORT)
FABER_LIST_OPS(f64, double, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_F64, 0.0, FABER_LIST_QSORT)
FABER_LIST_OPS(f32, float, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_F32, 0.0, FABER_LIST_QSORT)
FABER_LIST_OPS(d64, faber_dec, FABER_LIST_EQ_D64, FABER_LIST_LT_D64, ((faber_dec){0}), FABER_LIST_QSORT)
FABER_LIST_OPS(i8, int8_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(i16, int16_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(i32, int32_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(u8, uint8_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(u16, uint16_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(u32, uint32_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(u64, uint64_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(b8, uint8_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(b16, uint16_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(b32, uint32_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)
FABER_LIST_OPS(b64, uint64_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, 0, FABER_LIST_QSORT)

/* Sets (`copia<T>`): the list storage under the set contract, plus an
 * open-addressing index over the element positions so membership stays
 * constant-time while the storage keeps its insertion order. The index is
 * NULL until a set operation builds it, and `find` falls back to the scan,
 * so a value that never flowed through a set operation answers exactly as a
 * list. Element order is unspecified (D19.2), as the runner's. */
#define FABER_SET(NAME, TYPE, EQ, LT, HASH)                                             \
    /* The element's position, or -1: the index probe when one is built, the scan     \
     * otherwise. Equality is always EQ, so NaN (never ==) is never found and       \
     * signed zero (== across the sign) is found from either spelling. */           \
    static inline int64_t faber_set_##NAME##_find(const faber_list_##NAME *set,         \
                                                  TYPE item) {                          \
        if (set->set_slots != NULL) {                                                   \
            size_t at = (size_t)(HASH(item) & set->set_mask);                           \
            for (;;) {                                                                  \
                int64_t slot = set->set_slots[at];                                      \
                if (slot == 0) {                                                        \
                    return -1;                                                          \
                }                                                                       \
                if (EQ(set->items[slot - 1], item)) {                                   \
                    return slot - 1;                                                    \
                }                                                                       \
                at = (at + 1) & set->set_mask;                                          \
            }                                                                           \
        }                                                                               \
        {                                                                               \
            int64_t at;                                                                 \
            for (at = 0; at < set->len; at++) {                                         \
                if (EQ(set->items[at], item)) {                                         \
                    return at;                                                          \
                }                                                                       \
            }                                                                           \
        }                                                                               \
        return -1;                                                                      \
    }                                                                                   \
                                                                                        \
    static inline bool faber_set_##NAME##_has(const faber_list_##NAME *set,             \
                                              TYPE item) {                              \
        return faber_set_##NAME##_find(set, item) >= 0;                                 \
    }                                                                                   \
                                                                                        \
    /* (Re)build the index over the current elements. Delete compaction and index   \
     * growth rebuild here; the arena keeps the previous slot array, as list        \
     * growth keeps its previous buffer. */                                         \
    static inline void faber_set_##NAME##_index_build(faber_arena *arena,               \
                                                      faber_list_##NAME *set) {          \
        size_t capacity = faber_collection_index_capacity(set->len);                    \
        size_t bytes = faber_collection_size_mul(capacity, sizeof(int64_t));            \
        int64_t *slots = faber_alloc(arena, bytes);                                     \
        int64_t at;                                                                     \
        memset(slots, 0, bytes);                                                        \
        set->set_slots = slots;                                                         \
        set->set_mask = capacity - 1;                                                   \
        for (at = 0; at < set->len; at++) {                                             \
            size_t hole = (size_t)(HASH(set->items[at]) & set->set_mask);               \
            while (set->set_slots[hole] != 0) {                                         \
                hole = (hole + 1) & set->set_mask;                                      \
            }                                                                           \
            set->set_slots[hole] = at + 1;                                              \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    /* Register the element a push just appended, growing the index at the 0.7      \
     * load factor. */                                                                \
    static inline void faber_set_##NAME##_index_insert(faber_arena *arena,              \
                                                       faber_list_##NAME *set) {         \
        if (faber_collection_index_full(set->len, set->set_mask + 1)) {                 \
            faber_set_##NAME##_index_build(arena, set);                                 \
            return;                                                                     \
        }                                                                               \
        {                                                                               \
            size_t hole =                                                               \
                (size_t)(HASH(set->items[set->len - 1]) & set->set_mask);               \
            while (set->set_slots[hole] != 0) {                                         \
                hole = (hole + 1) & set->set_mask;                                      \
            }                                                                           \
            set->set_slots[hole] = set->len;                                            \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    /* Remove the deleted position's slot before the items compact: the run past    \
     * the hole shifts back so probe chains stay intact, then every stored        \
     * position above the deleted one decrements, as the compaction moves        \
     * those elements down one. No hashing of live elements, no allocation. */    \
    static inline void faber_set_##NAME##_index_remove(faber_list_##NAME *set,          \
                                                       TYPE item, int64_t at) {          \
        size_t hole = (size_t)(HASH(item) & set->set_mask);                             \
        size_t capacity = set->set_mask + 1;                                            \
        size_t scan;                                                                    \
        size_t i;                                                                       \
        while (set->set_slots[hole] != at + 1) {                                        \
            hole = (hole + 1) & set->set_mask;                                          \
        }                                                                               \
        scan = (hole + 1) & set->set_mask;                                              \
        while (set->set_slots[scan] != 0) {                                             \
            int64_t entry = set->set_slots[scan];                                       \
            size_t home =                                                               \
                (size_t)(HASH(set->items[entry - 1]) & set->set_mask);                  \
            if (((hole - home) & set->set_mask) < ((scan - home) & set->set_mask)) {    \
                set->set_slots[hole] = entry;                                           \
                set->set_slots[scan] = 0;                                               \
                hole = scan;                                                            \
            }                                                                           \
            scan = (scan + 1) & set->set_mask;                                          \
        }                                                                               \
        set->set_slots[hole] = 0;                                                       \
        for (i = 0; i < capacity; i++) {                                                \
            if (set->set_slots[i] > at + 1) {                                           \
                set->set_slots[i]--;                                                    \
            }                                                                           \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    static inline bool faber_set_##NAME##_add(faber_arena *arena,                       \
                                              faber_list_##NAME *set, TYPE item) {      \
        if (set->set_slots == NULL) {                                                   \
            faber_set_##NAME##_index_build(arena, set);                                 \
        }                                                                               \
        if (faber_set_##NAME##_find(set, item) >= 0) {                                  \
            return false;                                                               \
        }                                                                               \
        faber_list_##NAME##_push(arena, set, item);                                     \
        faber_set_##NAME##_index_insert(arena, set);                                    \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    static inline bool faber_set_##NAME##_delete(faber_list_##NAME *set, TYPE item) {   \
        int64_t at = faber_set_##NAME##_find(set, item);                                \
        if (at < 0) {                                                                   \
            return false;                                                               \
        }                                                                               \
        if (set->set_slots != NULL) {                                                   \
            faber_set_##NAME##_index_remove(set, item, at);                             \
        }                                                                               \
        memmove(set->items + at, set->items + at + 1,                                   \
                (size_t)(set->len - at - 1) * sizeof *set->items);                      \
        set->len--;                                                                     \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    /* `lista ↦ copia`: a new set with the list's distinct elements. */              \
    static inline faber_list_##NAME *faber_set_##NAME##_of(faber_arena *arena,          \
                                                           const faber_list_##NAME *list) { \
        faber_list_##NAME *out = faber_list_##NAME##_new(arena, 0);                     \
        int64_t at;                                                                     \
        for (at = 0; at < list->len; at++) {                                            \
            faber_set_##NAME##_add(arena, out, list->items[at]);                        \
        }                                                                               \
        return out;                                                                     \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_set_##NAME##_union(                          \
        faber_arena *arena, const faber_list_##NAME *a, const faber_list_##NAME *b) {   \
        faber_list_##NAME *out = faber_list_##NAME##_copy(arena, a);                    \
        int64_t at;                                                                     \
        faber_set_##NAME##_index_build(arena, out);                                     \
        for (at = 0; at < b->len; at++) {                                               \
            faber_set_##NAME##_add(arena, out, b->items[at]);                           \
        }                                                                               \
        return out;                                                                     \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_set_##NAME##_intersection(                   \
        faber_arena *arena, const faber_list_##NAME *a, const faber_list_##NAME *b) {   \
        faber_list_##NAME *out = faber_list_##NAME##_new(arena, 0);                     \
        int64_t at;                                                                     \
        for (at = 0; at < a->len; at++) {                                               \
            if (faber_set_##NAME##_find(b, a->items[at]) >= 0) {                        \
                faber_list_##NAME##_push(arena, out, a->items[at]);                     \
            }                                                                           \
        }                                                                               \
        faber_set_##NAME##_index_build(arena, out);                                     \
        return out;                                                                     \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_set_##NAME##_difference(                     \
        faber_arena *arena, const faber_list_##NAME *a, const faber_list_##NAME *b) {   \
        faber_list_##NAME *out = faber_list_##NAME##_new(arena, 0);                     \
        int64_t at;                                                                     \
        for (at = 0; at < a->len; at++) {                                               \
            if (faber_set_##NAME##_find(b, a->items[at]) < 0) {                         \
                faber_list_##NAME##_push(arena, out, a->items[at]);                     \
            }                                                                           \
        }                                                                               \
        faber_set_##NAME##_index_build(arena, out);                                     \
        return out;                                                                     \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##NAME *faber_set_##NAME##_difference_symmetric(           \
        faber_arena *arena, const faber_list_##NAME *a, const faber_list_##NAME *b) {   \
        faber_list_##NAME *left = faber_set_##NAME##_difference(arena, a, b);           \
        faber_list_##NAME *right = faber_set_##NAME##_difference(arena, b, a);          \
        return faber_set_##NAME##_union(arena, left, right);                            \
    }                                                                                   \
                                                                                        \
    static inline bool faber_set_##NAME##_is_subset(const faber_list_##NAME *a,         \
                                                    const faber_list_##NAME *b) {       \
        int64_t at;                                                                     \
        for (at = 0; at < a->len; at++) {                                               \
            if (faber_set_##NAME##_find(b, a->items[at]) < 0) {                         \
                return false;                                                           \
            }                                                                           \
        }                                                                               \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    static inline bool faber_set_##NAME##_is_strict_subset(const faber_list_##NAME *a,  \
                                                           const faber_list_##NAME *b) {\
        if (a->len >= b->len) {                                                         \
            return false;                                                               \
        }                                                                               \
        return faber_set_##NAME##_is_subset(a, b);                                      \
    }

FABER_SET(i64, int64_t, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, FABER_HASH_I64)
FABER_SET(text, faber_text, FABER_LIST_EQ_TEXT, FABER_LIST_LT_TEXT, FABER_HASH_TEXT)
FABER_SET(bool, bool, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_SCALAR, FABER_HASH_BOOL)
FABER_SET(f64, double, FABER_LIST_EQ_SCALAR, FABER_LIST_LT_F64, FABER_HASH_F64)

/* Maps (`tabula<K,V>`): parallel key and value lists in insertion order,
 * plus an open-addressing index over the key positions so lookups stay
 * constant-time, so a map is an arena pointer and every bind aliases (R1).
 * The lists keep insertion order and the index never reorders them; order
 * is unspecified, as the runner's (D19.2). Keys are `int` and `text` only
 * (the element classes the corpus uses). */
#define FABER_MAP(KN, KT, KEQ, KHASH, VN, VT)                                           \
    typedef struct faber_map_##KN##_##VN {                                             \
        faber_list_##KN *keys;                                                          \
        faber_list_##VN *values;                                                        \
        int64_t *slots; /* the key's position plus one; 0 is an empty slot */           \
        size_t mask;                                                                    \
    } faber_map_##KN##_##VN;                                                            \
                                                                                        \
    /* (Re)build the index over the keys. Delete compaction and index growth       \
     * rebuild here; the arena keeps the previous slot array, as list growth       \
     * keeps its previous buffer. */                                                \
    static inline void faber_map_##KN##_##VN##_index_build(                             \
        faber_arena *arena, faber_map_##KN##_##VN *map) {                               \
        size_t capacity = faber_collection_index_capacity(map->keys->len);              \
        size_t bytes = faber_collection_size_mul(capacity, sizeof(int64_t));            \
        int64_t *slots = faber_alloc(arena, bytes);                                     \
        int64_t at;                                                                     \
        memset(slots, 0, bytes);                                                        \
        map->slots = slots;                                                             \
        map->mask = capacity - 1;                                                       \
        for (at = 0; at < map->keys->len; at++) {                                       \
            size_t hole = (size_t)(KHASH(map->keys->items[at]) & map->mask);            \
            while (map->slots[hole] != 0) {                                             \
                hole = (hole + 1) & map->mask;                                          \
            }                                                                           \
            map->slots[hole] = at + 1;                                                  \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    static inline faber_map_##KN##_##VN *faber_map_##KN##_##VN##_new(                   \
        faber_arena *arena) {                                                           \
        faber_map_##KN##_##VN *map = faber_alloc(arena, sizeof *map);                   \
        map->keys = faber_list_##KN##_new(arena, 0);                                    \
        map->values = faber_list_##VN##_new(arena, 0);                                  \
        map->slots = NULL;                                                              \
        map->mask = 0;                                                                  \
        faber_map_##KN##_##VN##_index_build(arena, map);                                \
        return map;                                                                     \
    }                                                                                   \
                                                                                        \
    /* The key's position, or -1. */                                                    \
    static inline int64_t faber_map_##KN##_##VN##_find(                                 \
        const faber_map_##KN##_##VN *map, KT key) {                                     \
        size_t at = (size_t)(KHASH(key) & map->mask);                                   \
        for (;;) {                                                                      \
            int64_t slot = map->slots[at];                                              \
            if (slot == 0) {                                                            \
                return -1;                                                              \
            }                                                                           \
            if (KEQ(map->keys->items[slot - 1], key)) {                                 \
                return slot - 1;                                                        \
            }                                                                           \
            at = (at + 1) & map->mask;                                                  \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    static inline void faber_map_##KN##_##VN##_put(                                     \
        faber_arena *arena, faber_map_##KN##_##VN *map, KT key, VT value) {             \
        int64_t at = faber_map_##KN##_##VN##_find(map, key);                            \
        if (at >= 0) {                                                                  \
            map->values->items[at] = value;                                             \
            return;                                                                     \
        }                                                                               \
        faber_list_##KN##_push(arena, map->keys, key);                                  \
        faber_list_##VN##_push(arena, map->values, value);                              \
        if (faber_collection_index_full(map->keys->len, map->mask + 1)) {               \
            faber_map_##KN##_##VN##_index_build(arena, map);                            \
            return;                                                                     \
        }                                                                               \
        {                                                                               \
            size_t hole = (size_t)(KHASH(key) & map->mask);                             \
            while (map->slots[hole] != 0) {                                             \
                hole = (hole + 1) & map->mask;                                          \
            }                                                                           \
            map->slots[hole] = map->keys->len;                                          \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    static inline bool faber_map_##KN##_##VN##_get(                                     \
        const faber_map_##KN##_##VN *map, KT key, VT *out) {                            \
        int64_t at = faber_map_##KN##_##VN##_find(map, key);                            \
        if (at < 0) {                                                                   \
            return false;                                                               \
        }                                                                               \
        *out = map->values->items[at];                                                  \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    static inline bool faber_map_##KN##_##VN##_has(                                     \
        const faber_map_##KN##_##VN *map, KT key) {                                     \
        return faber_map_##KN##_##VN##_find(map, key) >= 0;                             \
    }                                                                                   \
                                                                                        \
    /* Remove the deleted key's slot before the lists compact: the run past the     \
     * hole shifts back so probe chains stay intact, then every stored position    \
     * above the deleted one decrements, as the compaction moves those keys down   \
     * one. No hashing of live keys, no allocation. */                              \
    static inline void faber_map_##KN##_##VN##_index_remove(                           \
        faber_map_##KN##_##VN *map, KT key, int64_t at) {                               \
        size_t hole = (size_t)(KHASH(key) & map->mask);                                 \
        size_t capacity = map->mask + 1;                                                \
        size_t scan;                                                                    \
        size_t i;                                                                       \
        while (map->slots[hole] != at + 1) {                                            \
            hole = (hole + 1) & map->mask;                                              \
        }                                                                               \
        scan = (hole + 1) & map->mask;                                                  \
        while (map->slots[scan] != 0) {                                                 \
            int64_t entry = map->slots[scan];                                           \
            size_t home =                                                               \
                (size_t)(KHASH(map->keys->items[entry - 1]) & map->mask);               \
            if (((hole - home) & map->mask) < ((scan - home) & map->mask)) {            \
                map->slots[hole] = entry;                                               \
                map->slots[scan] = 0;                                                   \
                hole = scan;                                                            \
            }                                                                           \
            scan = (scan + 1) & map->mask;                                              \
        }                                                                               \
        map->slots[hole] = 0;                                                           \
        for (i = 0; i < capacity; i++) {                                                \
            if (map->slots[i] > at + 1) {                                               \
                map->slots[i]--;                                                        \
            }                                                                           \
        }                                                                               \
    }                                                                                   \
                                                                                        \
    static inline bool faber_map_##KN##_##VN##_delete(                                  \
        faber_map_##KN##_##VN *map, KT key) {                                           \
        int64_t at = faber_map_##KN##_##VN##_find(map, key);                            \
        if (at < 0) {                                                                   \
            return false;                                                               \
        }                                                                               \
        faber_map_##KN##_##VN##_index_remove(map, key, at);                             \
        memmove(map->keys->items + at, map->keys->items + at + 1,                       \
                (size_t)(map->keys->len - at - 1) * sizeof *map->keys->items);          \
        map->keys->len--;                                                               \
        memmove(map->values->items + at, map->values->items + at + 1,                   \
                (size_t)(map->values->len - at - 1) * sizeof *map->values->items);      \
        map->values->len--;                                                             \
        return true;                                                                    \
    }                                                                                   \
                                                                                        \
    /* `tabula ↦ lista<T>`: the keys or the values in a new list. */                 \
    static inline faber_list_##KN *faber_map_##KN##_##VN##_keys(                        \
        faber_arena *arena, const faber_map_##KN##_##VN *map) {                         \
        return faber_list_##KN##_copy(arena, map->keys);                                \
    }                                                                                   \
                                                                                        \
    static inline faber_list_##VN *faber_map_##KN##_##VN##_values(                      \
        faber_arena *arena, const faber_map_##KN##_##VN *map) {                         \
        return faber_list_##VN##_copy(arena, map->values);                              \
    }

FABER_MAP(i64, int64_t, FABER_LIST_EQ_SCALAR, FABER_HASH_I64, i64, int64_t)
FABER_MAP(i64, int64_t, FABER_LIST_EQ_SCALAR, FABER_HASH_I64, text, faber_text)
FABER_MAP(text, faber_text, FABER_LIST_EQ_TEXT, FABER_HASH_TEXT, i64, int64_t)
FABER_MAP(text, faber_text, FABER_LIST_EQ_TEXT, FABER_HASH_TEXT, text, faber_text)

/* Dynamically tagged values. Every node, aggregate index, and aggregate item array is
 * owned by the current arena; there is no process-global value store. Tables keep text keys
 * in the runner's sorted order for dynamic display and extraction. */
struct faber_magnus;
typedef enum faber_valor_tag {
    FABER_VALOR_NIHIL,
    FABER_VALOR_BIVALENS,
    FABER_VALOR_NUMERUS,
    FABER_VALOR_FRACTUS,
    FABER_VALOR_TEXTUS,
    FABER_VALOR_LISTA,
    FABER_VALOR_TABULA,
    FABER_VALOR_MAGNUS
} faber_valor_tag;

typedef struct faber_valor faber_valor;
typedef struct faber_valor_tabula_entry {
    faber_text key;
    faber_valor *value;
} faber_valor_tabula_entry;

struct faber_valor {
    faber_valor_tag tag;
    union {
        bool bivalens;
        int64_t numerus;
        double fractus;
        faber_text textus;
        struct faber_magnus *magnus;
        struct {
            faber_valor **items;
            int64_t len;
        } lista;
        struct {
            faber_valor_tabula_entry *items;
            int64_t len;
            int64_t cap;
        } tabula;
    } as;
    faber_text magnus_text;
};

static inline faber_valor *faber_valor_alloc(faber_arena *arena, faber_valor_tag tag) {
    faber_valor *value = faber_alloc(arena, sizeof *value);
    memset(value, 0, sizeof *value);
    value->tag = tag;
    return value;
}

static inline faber_valor *faber_valor_nihil(faber_arena *arena) {
    return faber_valor_alloc(arena, FABER_VALOR_NIHIL);
}

static inline faber_valor *faber_valor_bivalens(faber_arena *arena, bool value) {
    faber_valor *out = faber_valor_alloc(arena, FABER_VALOR_BIVALENS);
    out->as.bivalens = value;
    return out;
}

static inline faber_valor *faber_valor_numerus(faber_arena *arena, int64_t value) {
    faber_valor *out = faber_valor_alloc(arena, FABER_VALOR_NUMERUS);
    out->as.numerus = value;
    return out;
}

static inline faber_valor *faber_valor_fractus(faber_arena *arena, double value) {
    faber_valor *out = faber_valor_alloc(arena, FABER_VALOR_FRACTUS);
    out->as.fractus = value;
    return out;
}

static inline faber_valor *faber_valor_textus(faber_arena *arena, faber_text value) {
    faber_valor *out = faber_valor_alloc(arena, FABER_VALOR_TEXTUS);
    out->as.textus = value;
    return out;
}

static inline int64_t faber_instans_from_valor(const faber_valor *value, int precision) {
    if (value == NULL || value->tag != FABER_VALOR_TEXTUS) {
        faber_trap_class("value to instant conversion failed", EX_DATAERR);
    }
    return faber_instans_from_text(value->as.textus, precision);
}

static inline bool faber_instans_try_from_valor(const faber_valor *value, int precision,
                                                 int64_t *out) {
    return value != NULL && value->tag == FABER_VALOR_TEXTUS &&
           faber_instans_try_from_text(value->as.textus, precision, out);
}

static inline faber_valor *faber_valor_lista_new(faber_arena *arena, int64_t length) {
    size_t bytes = faber_collection_allocation_size(length, sizeof(faber_valor *));
    faber_valor *out = faber_valor_alloc(arena, FABER_VALOR_LISTA);
    out->as.lista.items = bytes == 0 ? NULL : faber_alloc(arena, bytes);
    if (bytes != 0) {
        memset(out->as.lista.items, 0, bytes);
    }
    out->as.lista.len = length;
    return out;
}

static inline void faber_valor_lista_set(faber_valor *list, int64_t index,
                                         faber_valor *value) {
    list->as.lista.items[faber_list_index(index, list->as.lista.len)] = value;
}

static inline faber_valor *faber_valor_tabula_new(faber_arena *arena, int64_t capacity) {
    size_t bytes = faber_collection_allocation_size(capacity, sizeof(faber_valor_tabula_entry));
    faber_valor *out = faber_valor_alloc(arena, FABER_VALOR_TABULA);
    out->as.tabula.items = bytes == 0 ? NULL : faber_alloc(arena, bytes);
    out->as.tabula.len = 0;
    out->as.tabula.cap = capacity;
    return out;
}

static inline void faber_valor_tabula_put(faber_valor *table, faber_text key,
                                          faber_valor *value) {
    int64_t at;
    if (table == NULL || table->tag != FABER_VALOR_TABULA) {
        faber_trap("value table construction failed");
    }
    for (at = 0; at < table->as.tabula.len; ++at) {
        int order = strcmp(table->as.tabula.items[at].key, key);
        if (order == 0) {
            table->as.tabula.items[at].value = value;
            return;
        }
        if (order > 0) {
            break;
        }
    }
    if (table->as.tabula.len >= table->as.tabula.cap) {
        faber_trap("value table capacity exceeded");
    }
    memmove(table->as.tabula.items + at + 1, table->as.tabula.items + at,
            (size_t)(table->as.tabula.len - at) * sizeof *table->as.tabula.items);
    table->as.tabula.items[at] = (faber_valor_tabula_entry){key, value};
    table->as.tabula.len++;
}

static inline const faber_valor *faber_valor_tabula_get(const faber_valor *table,
                                                        const char *key) {
    int64_t at;
    if (table == NULL || table->tag != FABER_VALOR_TABULA || key == NULL) {
        return NULL;
    }
    for (at = 0; at < table->as.tabula.len; ++at) {
        if (strcmp(table->as.tabula.items[at].key, key) == 0) {
            return table->as.tabula.items[at].value;
        }
    }
    return NULL;
}

static inline bool faber_valor_textus_text(const faber_valor *value, faber_text *out) {
    if (value == NULL || value->tag != FABER_VALOR_TEXTUS) {
        return false;
    }
    *out = value->as.textus;
    return true;
}

static inline bool faber_valor_bivalens_bool(const faber_valor *value, bool *out) {
    if (value == NULL || value->tag != FABER_VALOR_BIVALENS) {
        return false;
    }
    *out = value->as.bivalens;
    return true;
}

static inline bool faber_valor_numerus_i64(const faber_valor *value, int64_t *out) {
    if (value == NULL || value->tag != FABER_VALOR_NUMERUS) {
        return false;
    }
    *out = value->as.numerus;
    return true;
}

static inline bool faber_valor_numerus_f64(const faber_valor *value, double *out) {
    if (value == NULL) {
        return false;
    }
    if (value->tag == FABER_VALOR_NUMERUS) {
        *out = (double)value->as.numerus;
        return true;
    }
    if (value->tag == FABER_VALOR_FRACTUS) {
        *out = value->as.fractus;
        return true;
    }
    return false;
}

/* Aggregate extraction validates the whole dynamic value before allocating its typed result.
 * A null result selects the caller's recovery as one transaction; no partial collection leaks
 * into the visible result. */
static inline faber_list_i64 *faber_valor_lista_numerus(faber_arena *arena,
                                                        const faber_valor *value) {
    faber_list_i64 *out;
    int64_t at;
    if (value == NULL || value->tag != FABER_VALOR_LISTA) {
        return NULL;
    }
    for (at = 0; at < value->as.lista.len; ++at) {
        if (value->as.lista.items[at] == NULL ||
            value->as.lista.items[at]->tag != FABER_VALOR_NUMERUS) {
            return NULL;
        }
    }
    out = faber_list_i64_new(arena, value->as.lista.len);
    for (at = 0; at < value->as.lista.len; ++at) {
        out->items[at] = value->as.lista.items[at]->as.numerus;
    }
    out->len = value->as.lista.len;
    return out;
}

static inline faber_map_text_i64 *faber_valor_tabula_numerus(
    faber_arena *arena, const faber_valor *value) {
    faber_map_text_i64 *out;
    int64_t at;
    if (value == NULL || value->tag != FABER_VALOR_TABULA) {
        return NULL;
    }
    for (at = 0; at < value->as.tabula.len; ++at) {
        faber_valor *item = value->as.tabula.items[at].value;
        if (item == NULL || item->tag != FABER_VALOR_NUMERUS) {
            return NULL;
        }
    }
    out = faber_map_text_i64_new(arena);
    for (at = 0; at < value->as.tabula.len; ++at) {
        faber_map_text_i64_put(arena, out, value->as.tabula.items[at].key,
                               value->as.tabula.items[at].value->as.numerus);
    }
    return out;
}

static inline size_t faber_valor_show_size(const faber_valor *value, faber_text yes,
                                            faber_text no, faber_text none);
static inline size_t faber_valor_show_write(const faber_valor *value, faber_text yes,
                                             faber_text no, faber_text none,
                                             char *out, size_t at);

static inline size_t faber_valor_show_size(const faber_valor *value, faber_text yes,
                                            faber_text no, faber_text none) {
    size_t size = 0;
    int64_t index;
    if (value == NULL) {
        return strlen(none);
    }
    switch (value->tag) {
    case FABER_VALOR_NIHIL:
        return strlen(none);
    case FABER_VALOR_BIVALENS:
        return strlen(value->as.bivalens ? yes : no);
    case FABER_VALOR_NUMERUS: {
        char buffer[32];
        return (size_t)snprintf(buffer, sizeof buffer, "%" PRId64, value->as.numerus);
    }
    case FABER_VALOR_FRACTUS: {
        char buffer[FABER_F64_TEXT];
        return strlen(faber_f64_text(value->as.fractus, buffer));
    }
    case FABER_VALOR_TEXTUS:
        return strlen(value->as.textus);
    case FABER_VALOR_MAGNUS:
        return strlen(value->magnus_text);
    case FABER_VALOR_LISTA:
        size = 2;
        for (index = 0; index < value->as.lista.len; ++index) {
            if (index > 0) {
                size = faber_collection_size_add(size, 2);
            }
            size = faber_collection_size_add(
                size, faber_valor_show_size(value->as.lista.items[index], yes, no, none));
        }
        return size;
    case FABER_VALOR_TABULA:
        size = 2;
        for (index = 0; index < value->as.tabula.len; ++index) {
            faber_valor_tabula_entry entry = value->as.tabula.items[index];
            if (index > 0) {
                size = faber_collection_size_add(size, 2);
            }
            size = faber_collection_size_add(size, faber_quote(NULL, entry.key));
            size = faber_collection_size_add(size, 4);
            size = faber_collection_size_add(size,
                faber_valor_show_size(entry.value, yes, no, none));
        }
        return size;
    }
    faber_trap("invalid value tag");
}

static inline size_t faber_valor_show_write(const faber_valor *value, faber_text yes,
                                             faber_text no, faber_text none,
                                             char *out, size_t at) {
    int64_t index;
    if (value == NULL) {
        size_t length = strlen(none);
        memcpy(out + at, none, length);
        return at + length;
    }
    switch (value->tag) {
    case FABER_VALOR_NIHIL: {
        size_t length = strlen(none);
        memcpy(out + at, none, length);
        return at + length;
    }
    case FABER_VALOR_BIVALENS: {
        faber_text text = value->as.bivalens ? yes : no;
        size_t length = strlen(text);
        memcpy(out + at, text, length);
        return at + length;
    }
    case FABER_VALOR_NUMERUS: {
        char buffer[32];
        int length = snprintf(buffer, sizeof buffer, "%" PRId64, value->as.numerus);
        memcpy(out + at, buffer, (size_t)length);
        return at + (size_t)length;
    }
    case FABER_VALOR_FRACTUS: {
        char buffer[FABER_F64_TEXT];
        const char *text = faber_f64_text(value->as.fractus, buffer);
        size_t length = strlen(text);
        memcpy(out + at, text, length);
        return at + length;
    }
    case FABER_VALOR_TEXTUS: {
        size_t length = strlen(value->as.textus);
        memcpy(out + at, value->as.textus, length);
        return at + length;
    }
    case FABER_VALOR_MAGNUS: {
        size_t length = strlen(value->magnus_text);
        memcpy(out + at, value->magnus_text, length);
        return at + length;
    }
    case FABER_VALOR_LISTA:
        out[at++] = '[';
        for (index = 0; index < value->as.lista.len; ++index) {
            if (index > 0) {
                out[at++] = ',';
                out[at++] = ' ';
            }
            at = faber_valor_show_write(value->as.lista.items[index], yes, no, none, out, at);
        }
        out[at++] = ']';
        return at;
    case FABER_VALOR_TABULA:
        out[at++] = '{';
        for (index = 0; index < value->as.tabula.len; ++index) {
            faber_valor_tabula_entry entry = value->as.tabula.items[index];
            size_t key_length;
            if (index > 0) {
                out[at++] = ',';
                out[at++] = ' ';
            }
            out[at++] = '"';
            key_length = faber_quote(out + at, entry.key);
            at += key_length;
            out[at++] = '"';
            out[at++] = ':';
            out[at++] = ' ';
            at = faber_valor_show_write(entry.value, yes, no, none, out, at);
        }
        out[at++] = '}';
        return at;
    }
    faber_trap("invalid value tag");
}

static inline faber_text faber_valor_show(faber_arena *arena, const faber_valor *value,
                                           faber_text yes, faber_text no, faber_text none) {
    size_t length = faber_valor_show_size(value, yes, no, none);
    char *buffer = faber_alloc(
        arena, faber_collection_size_add(sizeof(faber_text_header),
                                         faber_collection_size_add(length, 1)));
    char *out = buffer + sizeof(faber_text_header);
    size_t written = faber_valor_show_write(value, yes, no, none, out, 0);
    out[written] = '\0';
    return faber_text_seal(buffer, written,
                           faber_text_count_cps(out, written));
}
