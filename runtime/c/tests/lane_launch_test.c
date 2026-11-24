/* Lane-launch chunk pool, write log and independence checks; compile with
 * ASan/UBSan and -pthread. */
#include "faber.h"
#include <assert.h>
#include <setjmp.h>

static bool trapped_expected;
static char trapped_text[256];
static jmp_buf trapped;

static _Noreturn void lane_test_trap(const char *message) {
    size_t length = strlen(message);
    assert(trapped_expected);
    if (length >= sizeof trapped_text) length = sizeof trapped_text - 1;
    memcpy(trapped_text, message, length);
    trapped_text[length] = '\0';
    longjmp(trapped, 1);
}

#define faber_trap lane_test_trap
#include "faber_lane_launch.h"
#undef faber_trap

static void chunk_ranges_match_the_rust_table(void) {
    static const size_t lane_counts[] = {0, 1, 7, 64};
    static const size_t worker_counts[] = {1, 2, 7};
    size_t l;
    size_t w;
    for (l = 0; l < sizeof lane_counts / sizeof lane_counts[0]; l++) {
        for (w = 0; w < sizeof worker_counts / sizeof worker_counts[0]; w++) {
            size_t lanes = lane_counts[l];
            size_t workers = worker_counts[w];
            size_t expected_count = lanes < 4 * workers ? lanes : 4 * workers;
            size_t chunk;
            assert(faber_lane_chunk_count(lanes, workers) == expected_count);
            assert(faber_lane_chunk_count(lanes, 0) ==
                   (lanes < 4 ? lanes : 4));
            for (chunk = 0; chunk < expected_count; chunk++) {
                size_t base = lanes / expected_count;
                size_t extra = lanes % expected_count;
                size_t expected_lo =
                    chunk * base + (chunk < extra ? chunk : extra);
                size_t expected_hi =
                    expected_lo + base + (chunk < extra ? 1 : 0);
                size_t lo = SIZE_MAX;
                size_t hi = SIZE_MAX;
                size_t prev_lo;
                size_t prev_hi;
                assert(faber_lane_chunk_range(lanes, workers, chunk, &lo, &hi) == 1);
                assert(lo == expected_lo);
                assert(hi == expected_hi);
                if (chunk != 0) {
                    assert(faber_lane_chunk_range(lanes, workers, chunk - 1,
                                                  &prev_lo, &prev_hi) == 1);
                    assert(prev_hi == lo);
                } else {
                    assert(lo == 0);
                }
                if (chunk + 1 == expected_count) assert(hi == lanes);
            }
            {
                size_t lo = SIZE_MAX;
                size_t hi = SIZE_MAX;
                assert(faber_lane_chunk_range(lanes, workers, expected_count,
                                              &lo, &hi) == 0);
                assert(lo == SIZE_MAX && hi == SIZE_MAX);
            }
        }
    }
    /* The lane_launch.rs assertions, verbatim. */
    assert(faber_lane_chunk_count(0, 8) == 0);
    assert(faber_lane_chunk_count(3, 8) == 3);
    assert(faber_lane_chunk_count(100, 2) == 8);
    {
        static const size_t expected[8][2] = {{0, 3}, {3, 5}, {5, 7}, {7, 9},
                                              {9, 11}, {11, 13}, {13, 15},
                                              {15, 17}};
        size_t chunk;
        assert(faber_lane_chunk_count(17, 2) == 8);
        for (chunk = 0; chunk < 8; chunk++) {
            size_t lo = SIZE_MAX;
            size_t hi = SIZE_MAX;
            assert(faber_lane_chunk_range(17, 2, chunk, &lo, &hi) == 1);
            assert(lo == expected[chunk][0]);
            assert(hi == expected[chunk][1]);
        }
    }
    {
        size_t previous = SIZE_MAX;
        size_t chunk;
        for (chunk = 0; chunk < faber_lane_chunk_count(37, 3); chunk++) {
            size_t lo = SIZE_MAX;
            size_t hi = SIZE_MAX;
            assert(faber_lane_chunk_range(37, 3, chunk, &lo, &hi) == 1);
            if (previous != SIZE_MAX) assert(previous == lo);
            previous = hi;
        }
        assert(previous == 37);
    }
}

/* Same-chunk overlap: the chunk writes index 0 twice, last write wins. */
static int same_chunk_overlap(void *context, faber_arena *arena, size_t lo,
                              size_t hi, faber_lane_log *log,
                              size_t *fault_lane, void **fault_error) {
    (void)context;
    (void)arena;
    (void)lo;
    (void)hi;
    (void)fault_lane;
    (void)fault_error;
    faber_lane_log_write(log, 0, 0, 4, "aaaa");
    faber_lane_log_write(log, 0, 0, 2, "bb");
    return 0;
}

static void same_chunk_overlap_publishes_the_last_write(void) {
    char data[6] = "xxxxx";
    void *buffers[1];
    size_t fault_lane = SIZE_MAX;
    void *fault_error = (void *)1;
    size_t lo = SIZE_MAX;
    size_t hi = SIZE_MAX;

    buffers[0] = data;
    assert(faber_lane_chunk_range(1, 1, 0, &lo, &hi) == 1);
    assert(lo == 0 && hi == 1);
    assert(faber_lane_launch(1, 1, NULL, NULL, same_chunk_overlap, buffers, 1,
                             &fault_lane, &fault_error) == 0);
    assert(memcmp(data, "bbaa", 4) == 0);
    assert(data[4] == 'x');
    assert(fault_error == NULL);
}

/* Cross-chunk overlap: two chunks write bytes 0..4 of buffer 0. */
static int cross_chunk_overlap(void *context, faber_arena *arena, size_t lo,
                               size_t hi, faber_lane_log *log,
                               size_t *fault_lane, void **fault_error) {
    (void)context;
    (void)arena;
    (void)lo;
    (void)hi;
    (void)fault_lane;
    (void)fault_error;
    faber_lane_log_write(log, 0, 0, 4, "cccc");
    return 0;
}

static void cross_chunk_overlap_traps(void) {
    char data[5] = "xxxx";
    void *buffers[1];
    size_t fault_lane = 0;
    void *fault_error = NULL;

    buffers[0] = data;
    assert(faber_lane_chunk_count(2, 1) == 2);
    trapped_expected = true;
    if (setjmp(trapped) == 0) {
        (void)faber_lane_launch(2, 1, NULL, NULL, cross_chunk_overlap, buffers, 1,
                                &fault_lane, &fault_error);
        assert(false);
    }
    trapped_expected = false;
    assert(strcmp(trapped_text,
                  "buffer 0: chunks 0 and 1 both write bytes 0..4 (lanes must "
                  "write disjoint ranges)") == 0);
    /* No writes are published on the overlap path. */
    assert(memcmp(data, "xxxx", 4) == 0);
}

/* A fault prefix: chunk 1 stops after its write, chunks 2 and 3 complete. */
static int fault_prefix(void *context, faber_arena *arena, size_t lo,
                        size_t hi, faber_lane_log *log, size_t *fault_lane,
                        void **fault_error) {
    size_t lane = lo;
    char text[4] = {'a', 'a', 'a', 'a'};
    (void)arena;
    assert(hi == lo + 1);
    text[0] = (char)('a' + lane);
    faber_lane_log_write(log, 0, lane, 1, text);
    if (lane == 1) {
        *fault_lane = lane;
        *fault_error = context;
        return 1;
    }
    return 0;
}

static void fault_prefix_keeps_chunks_through_the_fault(void) {
    char data[4] = {'x', 'x', 'x', 'x'};
    void *buffers[1];
    size_t fault_lane = SIZE_MAX;
    void *fault_error = NULL;
    int marker = 7;

    buffers[0] = data;
    assert(faber_lane_chunk_count(4, 1) == 4);
    assert(faber_lane_launch(4, 1, &marker, NULL, fault_prefix, buffers, 1,
                             &fault_lane, &fault_error) != 0);
    assert(fault_lane == 1);
    assert(fault_error == &marker);
    assert(data[0] == 'a');
    assert(data[1] == 'b');
    /* Later chunks ran and logged writes, but their writes are dropped. */
    assert(data[2] == 'x');
    assert(data[3] == 'x');
}

/* Publication order: chunk 1 runs first, chunk 0 finishes last, and both
 * buffer identities alias one array. Chunk order still publishes last. */
static atomic_int order_next;
static atomic_int order_done;
static size_t order_sequence[2];

static int publish_order(void *context, faber_arena *arena, size_t lo,
                         size_t hi, faber_lane_log *log, size_t *fault_lane,
                         void **fault_error) {
    size_t chunk = lo;
    size_t slot;
    (void)context;
    (void)arena;
    (void)hi;
    (void)fault_lane;
    (void)fault_error;
    assert(hi == lo + 1);
    if (chunk == 0) {
        while (atomic_load_explicit(&order_done, memory_order_acquire) == 0) {
        }
        slot = (size_t)atomic_fetch_add_explicit(&order_next, 1,
                                                 memory_order_relaxed);
        assert(slot < 2);
        order_sequence[slot] = chunk;
        faber_lane_log_write(log, 0, 0, 4, "AAAA");
    } else {
        slot = (size_t)atomic_fetch_add_explicit(&order_next, 1,
                                                 memory_order_relaxed);
        assert(slot < 2);
        order_sequence[slot] = chunk;
        faber_lane_log_write(log, 1, 0, 4, "BBBB");
        atomic_store_explicit(&order_done, 1, memory_order_release);
    }
    return 0;
}

static void publication_follows_chunk_order_not_thread_order(void) {
    char shared[5] = "xxxx";
    void *buffers[2];
    size_t fault_lane = SIZE_MAX;
    void *fault_error = (void *)1;

    buffers[0] = shared;
    buffers[1] = shared;
    atomic_init(&order_next, 0);
    atomic_init(&order_done, 0);
    /* Two chunks, two workers: chunk 0 can wait for chunk 1. */
    assert(faber_lane_chunk_count(2, 2) == 2);
    assert(faber_lane_launch(2, 2, NULL, NULL, publish_order, buffers, 2,
                             &fault_lane, &fault_error) == 0);
    assert(order_sequence[0] == 1);
    assert(order_sequence[1] == 0);
    /* Chunk 1's write published last, so chunk order wins over thread order. */
    assert(memcmp(shared, "BBBB", 4) == 0);
    assert(fault_error == NULL);
}

static int worker_arena_text(void *context, faber_arena *arena, size_t lo,
                             size_t hi, faber_lane_log *log,
                             size_t *fault_lane, void **fault_error) {
    char **texts = context;
    size_t lane;
    (void)log;
    (void)fault_lane;
    (void)fault_error;
    for (lane = lo; lane < hi; lane++) {
        texts[lane] = faber_alloc(arena, 32);
        (void)snprintf((char *)texts[lane], 32, "lane %zu", lane);
    }
    return 0;
}

static void worker_arena_text_survives_join_and_splice(void) {
    enum { LANES = 37 };
    faber_arena root = {0};
    char *texts[LANES] = {0};
    size_t fault_lane = SIZE_MAX;
    void *fault_error = (void *)1;
    size_t lane;

    assert(faber_lane_launch(LANES, 7, texts, &root, worker_arena_text, NULL, 0,
                             &fault_lane, &fault_error) == 0);
    assert(root.head != NULL);
    for (lane = 0; lane < LANES; lane++) {
        char expected[32];
        (void)snprintf(expected, sizeof expected, "lane %zu", lane);
        assert(strcmp(texts[lane], expected) == 0);
    }
    assert(fault_error == NULL);
}

int main(void) {
    chunk_ranges_match_the_rust_table();
    same_chunk_overlap_publishes_the_last_write();
    cross_chunk_overlap_traps();
    fault_prefix_keeps_chunks_through_the_fault();
    publication_follows_chunk_order_not_thread_order();
    worker_arena_text_survives_join_and_splice();
    return 0;
}
