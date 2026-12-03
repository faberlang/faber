/* Lane-launch chunk pool, write log and independence checks; compile with
 * ASan/UBSan and -pthread. */
#include "faber.h"
#include <assert.h>
#include <setjmp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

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

static size_t fail_calloc_at;
static size_t calloc_calls;

static void *lane_test_calloc(size_t count, size_t size) {
    if (fail_calloc_at != 0 && ++calloc_calls == fail_calloc_at) return NULL;
    return calloc(count, size);
}

static atomic_int lane_test_creates;
static int lane_test_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                                    void *(*start)(void *), void *arg) {
    atomic_fetch_add(&lane_test_creates, 1);
    return pthread_create(thread, attr, start, arg);
}
static int lane_test_clock_step;
static uint64_t lane_test_clock;
static int lane_test_clock_gettime(clockid_t id, struct timespec *time) {
    if (!lane_test_clock_step) return clock_gettime(id, time);
    lane_test_clock += (uint64_t)lane_test_clock_step;
    time->tv_sec = (time_t)(lane_test_clock / 1000000000);
    time->tv_nsec = (long)(lane_test_clock % 1000000000);
    return 0;
}
#define pthread_create lane_test_pthread_create
#define clock_gettime lane_test_clock_gettime
#define calloc lane_test_calloc
#define faber_trap lane_test_trap
#define FABER_LANE_TEST_EXACT_CHUNKS 8
#include "faber_lane_launch.h"
#undef faber_trap
#undef calloc
#undef clock_gettime
#undef pthread_create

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

static void allocation_failures_trap(void) {
    size_t failure;
    for (failure = 1; failure <= 4; failure++) {
        size_t fault_lane = 0;
        void *fault_error = NULL;
        calloc_calls = 0;
        fail_calloc_at = failure;
        trapped_expected = true;
        if (setjmp(trapped) == 0) {
            (void)faber_lane_launch(2, 1, NULL, NULL, same_chunk_overlap, NULL, 0,
                                    &fault_lane, &fault_error);
            assert(false);
        }
        trapped_expected = false;
        fail_calloc_at = 0;
        assert(strcmp(trapped_text, "out of memory") == 0);
    }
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

/* Executor partitioning and worker reuse, observed through real pool runs:
 * every chunk is dispatched exactly once with the chunk-table range, and the
 * pool hands several chunks to one worker instead of one thread per chunk. */
static pthread_t reuse_threads[8];
static size_t reuse_lo[8];
static size_t reuse_hi[8];

static void reuse_body(void *context, faber_arena *arena, size_t chunk,
                       size_t lo, size_t hi) {
    (void)context;
    (void)arena;
    assert(chunk < 8);
    assert(reuse_lo[chunk] == SIZE_MAX);
    reuse_threads[chunk] = pthread_self();
    reuse_lo[chunk] = lo;
    reuse_hi[chunk] = hi;
}

static void executor_partitions_lanes_and_reuses_workers_within_a_launch(void) {
    size_t chunk;
    size_t distinct = 0;

    /* One worker: all chunks reuse the caller's thread, one after another. */
    for (chunk = 0; chunk < 8; chunk++) {
        reuse_threads[chunk] = pthread_self();
        reuse_lo[chunk] = SIZE_MAX;
        reuse_hi[chunk] = SIZE_MAX;
    }
    assert(faber_lane_chunk_count(17, 1) == 4);
    assert(faber_lane_pool_run(17, 1, NULL, NULL, reuse_body) == 0);
    for (chunk = 0; chunk < 4; chunk++) {
        size_t lo = SIZE_MAX;
        size_t hi = SIZE_MAX;
        assert(faber_lane_chunk_range(17, 1, chunk, &lo, &hi) == 1);
        assert(reuse_lo[chunk] == lo);
        assert(reuse_hi[chunk] == hi);
        assert(pthread_equal(reuse_threads[chunk], pthread_self()));
    }
    assert(reuse_lo[4] == SIZE_MAX);

    /* Two workers: the eight chunks run on at most two threads. */
    for (chunk = 0; chunk < 8; chunk++) {
        reuse_threads[chunk] = pthread_self();
        reuse_lo[chunk] = SIZE_MAX;
        reuse_hi[chunk] = SIZE_MAX;
    }
    assert(faber_lane_chunk_count(17, 2) == 8);
    assert(faber_lane_pool_run(17, 2, NULL, NULL, reuse_body) == 0);
    for (chunk = 0; chunk < 8; chunk++) {
        size_t lo = SIZE_MAX;
        size_t hi = SIZE_MAX;
        size_t earlier;
        assert(reuse_lo[chunk] != SIZE_MAX);
        assert(faber_lane_chunk_range(17, 2, chunk, &lo, &hi) == 1);
        assert(reuse_lo[chunk] == lo);
        assert(reuse_hi[chunk] == hi);
        for (earlier = 0; earlier < chunk; earlier++) {
            if (pthread_equal(reuse_threads[earlier], reuse_threads[chunk])) break;
        }
        if (earlier == chunk) distinct++;
    }
    assert(distinct <= 2);
}

/* In-place host callbacks: a launch chunk dispatches its own pool run and
 * writes through the context directly, with no kernel log involved. */
static char nested_inner[2][5];

static void nested_inner_body(void *context, faber_arena *arena, size_t chunk,
                              size_t lo, size_t hi) {
    char *out = context;
    size_t lane;
    (void)arena;
    (void)chunk;
    for (lane = lo; lane < hi; lane++) out[lane] = (char)('a' + lane);
}

static int nested_outer_chunk(void *context, faber_arena *arena, size_t lo,
                              size_t hi, faber_lane_log *log, size_t *fault_lane,
                              void **fault_error) {
    size_t chunk = lo;
    (void)context;
    (void)arena;
    (void)hi;
    (void)log;
    (void)fault_lane;
    (void)fault_error;
    assert(hi == lo + 1);
    assert(faber_lane_pool_run(4, 1, nested_inner[chunk], NULL,
                               nested_inner_body) == 0);
    return 0;
}

static void nested_host_callback_dispatches_its_own_pool(void) {
    void *buffers[2] = {NULL, NULL};
    size_t fault_lane = SIZE_MAX;
    void *fault_error = (void *)1;
    size_t slot;

    assert(faber_lane_chunk_count(2, 2) == 2);
    assert(faber_lane_launch(2, 2, NULL, NULL, nested_outer_chunk, buffers, 2,
                             &fault_lane, &fault_error) == 0);
    for (slot = 0; slot < 2; slot++) {
        assert(memcmp(nested_inner[slot], "abcd", 4) == 0);
    }
    assert(fault_error == NULL);
}

/* Two launches in flight at once, each on its own caller thread and pool. */
typedef struct concurrent_launch {
    char pattern;
    char data[8];
} concurrent_launch;

static int concurrent_pattern_chunk(void *context, faber_arena *arena, size_t lo,
                                    size_t hi, faber_lane_log *log,
                                    size_t *fault_lane, void **fault_error) {
    concurrent_launch *launch = context;
    size_t lane;
    (void)arena;
    (void)fault_lane;
    (void)fault_error;
    for (lane = lo; lane < hi; lane++) {
        faber_lane_log_write(log, 0, lane, 1, &launch->pattern);
    }
    return 0;
}

static void *concurrent_launch_thread(void *opaque) {
    concurrent_launch *launch = opaque;
    void *buffers[1];
    size_t fault_lane = SIZE_MAX;
    void *fault_error = (void *)1;
    buffers[0] = launch->data;
    assert(faber_lane_launch(8, 2, launch, NULL, concurrent_pattern_chunk,
                             buffers, 1, &fault_lane, &fault_error) == 0);
    assert(fault_error == NULL);
    return NULL;
}

static void concurrent_launches_stay_independent(void) {
    concurrent_launch first = {'p', {'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x'}};
    concurrent_launch second = {'q', {'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x'}};
    pthread_t threads[2];
    size_t lane;

    assert(faber_lane_chunk_count(8, 2) == 8);
    assert(pthread_create(&threads[0], NULL, concurrent_launch_thread, &first) == 0);
    assert(pthread_create(&threads[1], NULL, concurrent_launch_thread, &second) == 0);
    assert(pthread_join(threads[0], NULL) == 0);
    assert(pthread_join(threads[1], NULL) == 0);
    for (lane = 0; lane < 8; lane++) {
        assert(first.data[lane] == 'p');
        assert(second.data[lane] == 'q');
    }
}

/* Kernel fault under two workers: the faulting chunk is the last, so the
 * whole prefix publishes and the report carries its lane no matter which
 * worker ran which chunk. */
static int last_chunk_fault(void *context, faber_arena *arena, size_t lo,
                            size_t hi, faber_lane_log *log, size_t *fault_lane,
                            void **fault_error) {
    size_t lane = lo;
    char byte;
    (void)arena;
    (void)hi;
    assert(hi == lo + 1);
    byte = (char)('a' + lane);
    faber_lane_log_write(log, 0, lane, 1, &byte);
    if (lane == 3) {
        *fault_lane = lane;
        *fault_error = context;
        return 1;
    }
    return 0;
}

static void last_chunk_fault_publishes_the_prefix_under_two_workers(void) {
    char data[4] = {'x', 'x', 'x', 'x'};
    void *buffers[1];
    size_t fault_lane = SIZE_MAX;
    void *fault_error = NULL;
    int marker = 11;

    buffers[0] = data;
    assert(faber_lane_chunk_count(4, 2) == 4);
    assert(faber_lane_launch(4, 2, &marker, NULL, last_chunk_fault, buffers, 1,
                             &fault_lane, &fault_error) != 0);
    assert(fault_lane == 3);
    assert(fault_error == &marker);
    assert(memcmp(data, "abcd", 4) == 0);
}

/* Cross-chunk overlap under two workers: chunks 0 and 2 write the same bytes
 * and the independence check still traps after the workers join. */
static int spaced_cross_overlap(void *context, faber_arena *arena, size_t lo,
                                size_t hi, faber_lane_log *log,
                                size_t *fault_lane, void **fault_error) {
    size_t chunk = lo;
    (void)context;
    (void)arena;
    (void)hi;
    (void)fault_lane;
    (void)fault_error;
    assert(hi == lo + 1);
    if (chunk == 0 || chunk == 2) {
        faber_lane_log_write(log, 0, 0, 4, "cccc");
    }
    return 0;
}

static void cross_chunk_overlap_traps_under_two_workers(void) {
    char data[4] = {'x', 'x', 'x', 'x'};
    void *buffers[1];
    size_t fault_lane = 0;
    void *fault_error = NULL;

    buffers[0] = data;
    assert(faber_lane_chunk_count(4, 2) == 4);
    trapped_expected = true;
    if (setjmp(trapped) == 0) {
        (void)faber_lane_launch(4, 2, NULL, NULL, spaced_cross_overlap, buffers, 1,
                                &fault_lane, &fault_error);
        assert(false);
    }
    trapped_expected = false;
    assert(strcmp(trapped_text,
                  "buffer 0: chunks 0 and 2 both write bytes 0..4 (lanes must "
                  "write disjoint ranges)") == 0);
    assert(memcmp(data, "xxxx", 4) == 0);
}

static void host_chunks_write_disjoint_ranges(void *opaque, faber_arena *arena,
                                               size_t lo, size_t hi) {
    size_t *seen = opaque;
    size_t lane;
    (void)arena;
    for (lane = lo; lane < hi; lane++) {
        faber_trap_lane(lane);
        seen[lane]++;
    }
}

static void host_launch_partitions_in_place(void) {
    size_t seen[64] = {0};
    faber_host_lane_launch(64, 4, 1, seen, NULL, host_chunks_write_disjoint_ranges);
    for (size_t lane = 0; lane < 64; lane++) assert(seen[lane] == 1);
}

static void host_fault_at(size_t lane, const char *text, int exit_class) {
    faber_trap_lane(lane);
    faber_trap_class(text, exit_class);
}

static void host_chunks_fault_on_two_lanes(void *opaque, faber_arena *arena,
                                            size_t lo, size_t hi) {
    (void)opaque;
    (void)arena;
    for (size_t lane = lo; lane < hi; lane++) {
        faber_trap_lane(lane);
        if (lane == 3) host_fault_at(lane, "lowest host lane", EX_DATAERR);
        if (lane == 19) host_fault_at(lane, "higher host lane", EX_SOFTWARE);
    }
}

static void host_launch_reports_lowest_lane_after_join(void) {
    faber_trap_frame frame;
    faber_trap_frame_push(&frame, 0);
    if (setjmp(frame.jump) == 0) {
        faber_host_lane_launch(64, 4, 1, NULL, NULL, host_chunks_fault_on_two_lanes);
        assert(false);
    }
    faber_trap_frame_pop(&frame);
    assert(frame.trapped);
    assert(frame.lane == 0); /* reporting is a normal outer trap, after joining */
    assert(frame.exit_class == EX_DATAERR);
    assert(strcmp((const char *)frame.message, "lowest host lane") == 0);
    free(frame.message);
}

static void host_nested_callback(void *opaque, faber_arena *arena,
                                 size_t lo, size_t hi);

static void host_nested_child(void *opaque, faber_arena *arena,
                              size_t lo, size_t hi) {
    (void)opaque;
    (void)arena;
    for (size_t lane = lo; lane < hi; lane++) {
        faber_trap_lane(lane);
        if (lane == 7) faber_trap_class("nested host frame", EX_DATAERR);
    }
}

static void host_nested_callback(void *opaque, faber_arena *arena,
                                 size_t lo, size_t hi) {
    (void)opaque;
    (void)arena;
    for (size_t lane = lo; lane < hi; lane++) {
        faber_trap_lane(lane);
        if (lane == 5) faber_host_lane_launch(32, 2, 1, NULL, NULL, host_nested_child);
    }
}

static void nested_host_trap_frames_restore_the_outer_lane(void) {
    faber_host_lane_fault fault = {0};
    faber_host_lane_work work = {
        NULL, host_nested_callback, 0, &fault
    };
    faber_host_lane_invoke(&work, NULL, 0, 0, 8);
    assert(fault.trapped);
    assert(fault.lane == 5);
    assert(fault.exit_class == EX_DATAERR);
    assert(strcmp(fault.message, "nested host frame") == 0);
    free(fault.message);
}

static void host_long_fault(void *opaque, faber_arena *arena, size_t lo, size_t hi) {
    (void)arena; (void)hi;
    if (lo == 0) faber_trap_class(opaque, EX_DATAERR);
}

static void host_launch_preserves_long_messages(void) {
    char text[1024];
    faber_trap_frame frame;
    memset(text, 'x', sizeof text - 1);
    text[sizeof text - 1] = '\0';
    faber_trap_frame_push(&frame, 0);
    if (setjmp(frame.jump) == 0) {
        faber_host_lane_launch(64, 4, 1, text, NULL, host_long_fault);
        assert(false);
    }
    faber_trap_frame_pop(&frame);
    assert(frame.exit_class == EX_DATAERR);
    assert(strcmp(frame.message, text) == 0);
    free(frame.message);
}

typedef struct host_overlap_case {
    const char *message;
    int exit_class;
} host_overlap_case;

static pthread_mutex_t host_overlap_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t host_overlap_cond = PTHREAD_COND_INITIALIZER;
static int host_overlap_arrived;

static void host_overlap_fault(void *opaque, faber_arena *arena, size_t lo, size_t hi) {
    host_overlap_case *test = opaque;
    (void)arena; (void)hi;
    if (lo != 0) return;
    assert(pthread_mutex_lock(&host_overlap_mutex) == 0);
    host_overlap_arrived++;
    assert(pthread_cond_broadcast(&host_overlap_cond) == 0);
    while (host_overlap_arrived < 2)
        assert(pthread_cond_wait(&host_overlap_cond, &host_overlap_mutex) == 0);
    assert(pthread_mutex_unlock(&host_overlap_mutex) == 0);
    faber_trap_class(test->message, test->exit_class);
}

static void *host_overlap_thread(void *opaque) {
    host_overlap_case *test = opaque;
    faber_trap_frame frame;
    faber_trap_frame_push(&frame, 0);
    if (setjmp(frame.jump) == 0) {
        faber_host_lane_launch(16, 1, 1, test, NULL, host_overlap_fault);
        assert(false);
    }
    faber_trap_frame_pop(&frame);
    assert(frame.exit_class == test->exit_class);
    assert(strcmp(frame.message, test->message) == 0);
    free(frame.message);
    return NULL;
}

static void overlapping_host_launch_traps_are_isolated(void) {
    host_overlap_case tests[2] = {{"first launch", EX_DATAERR},
                                  {"second launch", EX_SOFTWARE}};
    pthread_t threads[2];
    for (size_t i = 0; i < 2; i++)
        assert(pthread_create(&threads[i], NULL, host_overlap_thread, &tests[i]) == 0);
    for (size_t i = 0; i < 2; i++) assert(pthread_join(threads[i], NULL) == 0);
}

typedef struct inline_probe_case {
    size_t lanes;
    unsigned int workers;
    size_t seen[32];
} inline_probe_case;

static int inline_probe_chunk(void *opaque, faber_arena *arena, size_t lo,
                              size_t hi, faber_lane_log *log,
                              size_t *fault_lane, void **fault_error) {
    inline_probe_case *test = opaque;
    size_t chunk;
    (void)arena; (void)log; (void)fault_lane; (void)fault_error;
    for (chunk = 0; chunk < faber_lane_chunk_count(test->lanes, test->workers); chunk++) {
        size_t expected_lo, expected_hi;
        assert(faber_lane_chunk_range(test->lanes, test->workers, chunk,
                                      &expected_lo, &expected_hi));
        if (lo == expected_lo && hi == expected_hi) break;
    }
    assert(chunk < 32);
    test->seen[chunk]++;
    return 0;
}

static void adaptive_kernel_keeps_chunk_ranges(void) {
    inline_probe_case test = {101, 2, {0}};
    size_t fault_lane;
    void *fault_error;
    int mode;
    for (mode = 0; mode < 2; mode++) {
        memset(test.seen, 0, sizeof test.seen);
        atomic_store(&lane_test_creates, 0);
        lane_test_clock = 0;
        lane_test_clock_step = mode ? 100000 : 1;
        assert(faber_lane_launch(test.lanes, test.workers, &test, NULL,
                                 inline_probe_chunk, NULL, 0,
                                 &fault_lane, &fault_error) == 0);
        assert(atomic_load(&lane_test_creates) == mode);
        for (size_t i = 0; i < 8; i++) assert(test.seen[i] == 1);
        assert(fault_lane == 0 && fault_error == NULL);
    }
    lane_test_clock_step = 0;
}

static void adaptive_small_kernel_keeps_chunk_ranges(void) {
    inline_probe_case test = {7, 2, {0}};
    size_t fault_lane;
    void *fault_error;
    for (int mode = 0; mode < 2; mode++) {
        memset(test.seen, 0, sizeof test.seen);
        atomic_store(&lane_test_creates, 0);
        lane_test_clock = 0;
        lane_test_clock_step = mode ? 100000 : 1;
        assert(faber_lane_launch(test.lanes, test.workers, &test, NULL,
                                 inline_probe_chunk, NULL, 0,
                                 &fault_lane, &fault_error) == 0);
        assert(atomic_load(&lane_test_creates) == mode);
        for (size_t i = 0; i < 7; i++) assert(test.seen[i] == 1);
        assert(fault_lane == 0 && fault_error == NULL);
    }
    lane_test_clock_step = 0;
}

/* The lanes-small launch shape: repeated 100-lane, 8-worker kernels whose
 * lanes each write one disjoint f64 element. With a fast clock the adaptive
 * probe must run every launch inline (no thread creation at all); with a slow
 * clock the probe hands the remainder to the pool. Both paths must agree with
 * the sequential oracle: after N launches lane i holds N + i. */
enum { WORKLOAD_LANES = 100, WORKLOAD_WORKERS = 8, WORKLOAD_LAUNCHES = 300 };

typedef struct workload_state {
    double seed;
    double out[WORKLOAD_LANES];
} workload_state;

static int workload_element_chunk(void *opaque, faber_arena *arena, size_t lo,
                                  size_t hi, faber_lane_log *log,
                                  size_t *fault_lane, void **fault_error) {
    workload_state *state = opaque;
    size_t lane;
    (void)arena;
    (void)fault_lane;
    (void)fault_error;
    for (lane = lo; lane < hi; lane++) {
        double value = state->seed + (double)lane;
        faber_lane_log_write(log, 0, lane, sizeof value, &value);
    }
    return 0;
}

static void repeated_small_launches_avoid_threads_and_match_the_oracle(void) {
    workload_state state;
    void *buffers[1];
    size_t fault_lane;
    void *fault_error;
    int mode;
    size_t launch;
    for (mode = 0; mode < 2; mode++) {
        memset(state.out, 0, sizeof state.out);
        atomic_store(&lane_test_creates, 0);
        lane_test_clock = 0;
        lane_test_clock_step = mode ? 100000 : 1;
        for (launch = 1; launch <= WORKLOAD_LAUNCHES; launch++) {
            state.seed = (double)launch;
            buffers[0] = state.out;
            fault_error = (void *)1;
            assert(faber_lane_launch(WORKLOAD_LANES, WORKLOAD_WORKERS, &state,
                                     NULL, workload_element_chunk, buffers, 1,
                                     &fault_lane, &fault_error) == 0);
            assert(fault_error == NULL);
        }
        if (mode == 0) assert(atomic_load(&lane_test_creates) == 0);
        else assert(atomic_load(&lane_test_creates) > 0);
        for (size_t lane = 0; lane < WORKLOAD_LANES; lane++) {
            double expected = (double)WORKLOAD_LAUNCHES + (double)lane;
            assert(state.out[lane] == expected);
        }
    }
    lane_test_clock_step = 0;
}

static int inline_snapshot_fault(void *opaque, faber_arena *arena, size_t lo,
                                 size_t hi, faber_lane_log *log,
                                 size_t *fault_lane, void **fault_error) {
    char *data = opaque;
    char value = 'a';
    (void)arena; (void)hi;
    assert(data[0] == 'x');
    faber_lane_log_write(log, 0, lo, 1, &value);
    if (lo >= 13 && lo < 26) {
        *fault_lane = lo;
        *fault_error = opaque;
        return 1;
    }
    return 0;
}

static void inline_kernel_preserves_fault_prefix_and_overlap(void) {
    char data[101];
    void *buffers[] = {data};
    size_t fault_lane;
    void *fault_error;
    memset(data, 'x', sizeof data);
    lane_test_clock = 0;
    lane_test_clock_step = 1;
    atomic_store(&lane_test_creates, 0);
    assert(faber_lane_launch(101, 2, data, NULL, inline_snapshot_fault,
                             buffers, 1, &fault_lane, &fault_error) == 1);
    assert(atomic_load(&lane_test_creates) == 0);
    assert(fault_lane == 13 && fault_error == data);
    assert(data[0] == 'a' && data[13] == 'a' && data[26] == 'x');
    memset(data, 'x', sizeof data);
    trapped_expected = true;
    if (setjmp(trapped) == 0) {
        (void)faber_lane_launch(101, 2, NULL, NULL, cross_chunk_overlap,
                                buffers, 1, &fault_lane, &fault_error);
        assert(false);
    }
    trapped_expected = false;
    assert(strcmp(trapped_text, "buffer 0: chunks 0 and 1 both write bytes 0..4 "
                               "(lanes must write disjoint ranges)") == 0);
    assert(data[0] == 'x');
    lane_test_clock_step = 0;
}

static void inline_kernel_splices_its_arena(void) {
    char *texts[101] = {0};
    faber_arena root = {0};
    size_t fault_lane;
    void *fault_error;
    lane_test_clock = 0;
    lane_test_clock_step = 1;
    atomic_store(&lane_test_creates, 0);
    assert(faber_lane_launch(101, 2, texts, &root, worker_arena_text, NULL, 0,
                             &fault_lane, &fault_error) == 0);
    assert(atomic_load(&lane_test_creates) == 0);
    assert(root.head != NULL && fault_error == NULL);
    for (size_t i = 0; i < 101; i++) {
        char expected[32];
        (void)snprintf(expected, sizeof expected, "lane %zu", i);
        assert(strcmp(texts[i], expected) == 0);
    }
    while (root.head != NULL) {
        faber_chunk *next = root.head->next;
        free(root.head);
        root.head = next;
    }
    lane_test_clock_step = 0;
}

int main(void) {
    inline_kernel_splices_its_arena();
    inline_kernel_preserves_fault_prefix_and_overlap();
    adaptive_small_kernel_keeps_chunk_ranges();
    adaptive_kernel_keeps_chunk_ranges();
    repeated_small_launches_avoid_threads_and_match_the_oracle();
    overlapping_host_launch_traps_are_isolated();
    host_launch_preserves_long_messages();
    host_launch_partitions_in_place();
    host_launch_reports_lowest_lane_after_join();
    nested_host_trap_frames_restore_the_outer_lane();
    allocation_failures_trap();
    chunk_ranges_match_the_rust_table();
    same_chunk_overlap_publishes_the_last_write();
    cross_chunk_overlap_traps();
    fault_prefix_keeps_chunks_through_the_fault();
    publication_follows_chunk_order_not_thread_order();
    worker_arena_text_survives_join_and_splice();
    executor_partitions_lanes_and_reuses_workers_within_a_launch();
    nested_host_callback_dispatches_its_own_pool();
    concurrent_launches_stay_independent();
    last_chunk_fault_publishes_the_prefix_under_two_workers();
    cross_chunk_overlap_traps_under_two_workers();
    return 0;
}
