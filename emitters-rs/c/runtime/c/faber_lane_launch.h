/* Host execution for generated lane kernels: contiguous chunks over a
 * caller-owned pthread pool, one write log per chunk, and the cross-chunk
 * write-independence rule. Ported from runtime/rust/src/lane_launch.rs.
 *
 * Scheduling, pthread creation and joins live in the launch-scoped pool
 * executor (faber_lane_pool_run): balanced contiguous chunks pulled from one
 * atomic counter by min(workers, chunks) pthreads plus the caller, each with
 * its private arena, spliced into the root after every worker joined. Kernel
 * launches and in-place host callbacks dispatch through the same executor, so
 * a host callback adds no pthread machinery of its own.
 *
 * A chunk callback receives its physical worker's private arena and appends
 * element stores to its own log with faber_lane_log_write. It returns nonzero
 * after setting *fault_lane and *fault_error when it stopped. Reads use the
 * caller's launch-start snapshot, so a launch never observes its own logged
 * writes. Same-chunk writes may overlap (last write wins); writes in distinct
 * chunks may not. After joining, the caller splices worker arenas into the root.
 *
 * Needs faber.h for faber_trap, the exact integer types and allocation. */
#ifndef FABER_LANE_LAUNCH_H
#define FABER_LANE_LAUNCH_H
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Bytes carried by one logged element write; every element family fits. */
#define FABER_LANE_WRITE_BYTES 16

/* One element store: `buffer` names the destination in the launch buffer
 * table, `index` is the row-major element index, `size` the element width. */
typedef struct faber_lane_write {
    uint32_t buffer;
    size_t index;
    size_t size;
    unsigned char bytes[FABER_LANE_WRITE_BYTES];
} faber_lane_write;

/* Growable malloc vector of the writes one chunk made before it returned. */
typedef struct faber_lane_log {
    faber_lane_write *writes;
    size_t length;
    size_t capacity;
} faber_lane_log;

/* One chunk of lanes `[lo, hi)`. A nonzero return means the chunk stopped and
 * reported the first faulting lane and its error through the out-pointers. */
typedef int (*faber_lane_chunk)(void *context, faber_arena *arena, size_t lo,
                                size_t hi, faber_lane_log *log,
                                size_t *fault_lane, void **fault_error);

/* Contiguous chunk count: min(lanes, 4 * max(workers, 1)). */
static inline __attribute__((unused)) size_t
faber_lane_chunk_count(size_t lanes, size_t workers) {
    size_t scaled = workers == 0 ? 1 : workers;
    if (scaled > SIZE_MAX / 4) scaled = SIZE_MAX / 4;
    return lanes < scaled * 4 ? lanes : scaled * 4;
}

/* Balanced contiguous chunk range in row-major linear lane order. Returns
 * false, leaving the out-parameters untouched, when `chunk` is out of range. */
static inline __attribute__((unused)) int
faber_lane_chunk_range(size_t lanes, size_t workers, size_t chunk, size_t *lo,
                       size_t *hi) {
    size_t count = faber_lane_chunk_count(lanes, workers);
    size_t base;
    size_t extra;
    size_t start;
    if (chunk >= count) return 0;
    base = lanes / count;
    extra = lanes % count;
    start = chunk * base + (chunk < extra ? chunk : extra);
    *lo = start;
    *hi = start + base + (chunk < extra ? 1 : 0);
    return 1;
}

/* Append one element write to a chunk log. Every store counts as a write:
 * there is no changed-value filter. `size` is at most FABER_LANE_WRITE_BYTES. */
static inline __attribute__((unused)) void
faber_lane_log_write(faber_lane_log *log, uint32_t buffer, size_t index,
                     size_t size, const void *bytes) {
    faber_lane_write *write;
    if (size > FABER_LANE_WRITE_BYTES) {
        faber_trap("lane write element exceeds the logged byte width");
    }
    if (log->length == log->capacity) {
        size_t capacity = log->capacity == 0 ? 8 : log->capacity * 2;
        faber_lane_write *grown;
        if (capacity > SIZE_MAX / (2 * sizeof *grown)) faber_trap("out of memory");
        grown = realloc(log->writes, capacity * sizeof *grown);
        if (grown == NULL) faber_trap("out of memory");
        log->writes = grown;
        log->capacity = capacity;
    }
    write = &log->writes[log->length];
    log->length++;
    write->buffer = buffer;
    write->index = index;
    write->size = size;
    memset(write->bytes, 0, sizeof write->bytes);
    if (size != 0) memcpy(write->bytes, bytes, size);
}

/* One launch-scoped body of the pool executor: chunk `chunk` covers lanes
 * `[lo, hi)` and runs on the executing worker's private arena. In-place host
 * callbacks write through `context` directly; kernel launches adapt their
 * chunk callbacks onto this shape (see faber_lane_launch_body). */
typedef void (*faber_lane_pool_body)(void *context, faber_arena *arena,
                                     size_t chunk, size_t lo, size_t hi);

typedef struct faber_lane_pool_work {
    void *context;
    faber_lane_pool_body body;
    size_t count;
    size_t base;
    size_t extra;
    atomic_size_t next;
} faber_lane_pool_work;

typedef struct faber_lane_pool_runner {
    faber_lane_pool_work *work;
    faber_arena arena;
} faber_lane_pool_runner;

/* Pull chunks from the shared counter until it is exhausted. Each chunk runs
 * exactly once; the body's failure to stop is the caller's business (a kernel
 * chunk reports its fault and the launch drops later chunks at publication). */
static inline __attribute__((unused)) void *
faber_lane_pool_worker(void *opaque) {
    faber_lane_pool_runner *runner = opaque;
    faber_lane_pool_work *work = runner->work;
    size_t chunk;
    while ((chunk = atomic_fetch_add_explicit(&work->next, 1,
                                              memory_order_relaxed)) < work->count) {
        size_t lo = chunk * work->base + (chunk < work->extra ? chunk : work->extra);
        size_t hi = lo + work->base + (chunk < work->extra ? 1 : 0);
        work->body(work->context, &runner->arena, chunk, lo, hi);
    }
    return NULL;
}

/* Dispatch one launch's balanced chunks over min(workers, chunks) pthreads
 * plus the caller: the common executor behind kernel launches and in-place
 * host callbacks. `root_arena` receives the worker arenas' chunks after every
 * worker has joined; it may be NULL only when the body does not allocate.
 * Returns 0 after every chunk ran and every worker joined. Returns nonzero
 * only when the pool could not be created: created workers were joined and
 * their arenas spliced into `root_arena`, and the caller releases and traps.
 *
 * # Panics
 * Traps when a worker cannot be joined or a worker allocated without a root
 * arena. */
static inline __attribute__((unused)) int
faber_lane_pool_run_chunks(size_t lanes, size_t chunks, unsigned int workers,
                           void *context, faber_arena *root_arena,
                           faber_lane_pool_body body) {
    faber_lane_pool_work work;
    faber_lane_pool_runner *runners;
    pthread_t *threads = NULL;
    size_t worker_count;
    size_t created = 0;
    size_t index;
    if (body == NULL) faber_trap("lane launch without a chunk callback");
    work.context = context;
    work.body = body;
    work.count = chunks < lanes ? chunks : lanes;
    if (work.count == 0) return 0;
    work.base = lanes / work.count;
    work.extra = lanes % work.count;
    atomic_init(&work.next, 0);
    worker_count = workers == 0 ? 1 : (size_t)workers;
    if (worker_count > work.count) worker_count = work.count;
    runners = calloc(worker_count, sizeof *runners);
    if (runners == NULL) faber_trap("out of memory");
    for (index = 0; index < worker_count; index++) runners[index].work = &work;
    if (worker_count > 1) {
        threads = malloc((worker_count - 1) * sizeof *threads);
        if (threads == NULL) {
            free(runners);
            faber_trap("out of memory");
        }
        for (index = 0; index + 1 < worker_count; index++) {
            if (pthread_create(&threads[index], NULL, faber_lane_pool_worker,
                               &runners[index]) != 0) {
                break;
            }
            created++;
        }
        if (created + 1 != worker_count) {
            for (index = 0; index < created; index++) {
                if (pthread_join(threads[index], NULL) != 0) {
                    free(threads);
                    free(runners);
                    faber_trap("lane launch worker join failed");
                }
            }
            if (root_arena != NULL) {
                for (index = 0; index < worker_count; index++)
                    faber_arena_splice(root_arena, &runners[index].arena);
            }
            free(threads);
            free(runners);
            return 1;
        }
    }
    (void)faber_lane_pool_worker(&runners[worker_count - 1]);
    for (index = 0; index < created; index++) {
        if (pthread_join(threads[index], NULL) != 0) {
            free(threads);
            free(runners);
            faber_trap("lane launch worker join failed");
        }
    }
    free(threads);
    if (root_arena == NULL) {
        for (index = 0; index < worker_count; index++) {
            if (runners[index].arena.head != NULL) {
                free(runners);
                faber_trap("lane launch allocated without a root arena");
            }
        }
    } else {
        for (index = 0; index < worker_count; index++)
            faber_arena_splice(root_arena, &runners[index].arena);
    }
    free(runners);
    return 0;
}

/* Existing kernel entry point: use the standard saturating 4x-worker chunk
 * policy while host callbacks may choose a smaller adaptive count. */
static inline __attribute__((unused)) int
faber_lane_pool_run(size_t lanes, unsigned int workers, void *context,
                    faber_arena *root_arena, faber_lane_pool_body body) {
    size_t chunks = faber_lane_chunk_count(lanes, workers == 0 ? 1 : (size_t)workers);
    return faber_lane_pool_run_chunks(lanes, chunks, workers, context, root_arena,
                                      body);
}

typedef void (*faber_host_lane_chunk)(void *context, faber_arena *arena,
                                      size_t lo, size_t hi);

typedef struct faber_host_lane_fault {
    size_t lane;
    int exit_class;
    int trapped;
    char *message;
} faber_host_lane_fault;

typedef struct faber_host_lane_work {
    void *context;
    faber_host_lane_chunk chunk;
    size_t offset;
    faber_host_lane_fault *faults;
} faber_host_lane_work;

static inline __attribute__((unused)) void
faber_host_lane_invoke(faber_host_lane_work *work, faber_arena *arena,
                       size_t chunk, size_t lo, size_t hi) {
    faber_trap_frame frame;
    faber_trap_frame_push(&frame, work->offset + lo);
    if (setjmp(frame.jump) == 0) {
        work->chunk(work->context, arena, work->offset + lo, work->offset + hi);
    }
    faber_trap_frame_pop(&frame);
    if (frame.trapped) {
        faber_host_lane_fault *fault = &work->faults[chunk];
        fault->trapped = 1;
        fault->lane = frame.lane;
        fault->exit_class = frame.exit_class;
        fault->message = frame.message;
    }
}

static inline __attribute__((unused)) void
faber_host_lane_pool_body(void *opaque, faber_arena *arena, size_t chunk,
                          size_t lo, size_t hi) {
    faber_host_lane_work *work = opaque;
    faber_host_lane_invoke(work, arena, chunk, lo, hi);
}

static inline __attribute__((unused)) uint64_t
faber_host_lane_now_ns(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
    if ((uint64_t)now.tv_sec > UINT64_MAX / UINT64_C(1000000000)) return UINT64_MAX;
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static inline __attribute__((unused)) uint64_t
faber_host_lane_remaining_estimate(uint64_t elapsed, size_t remaining,
                                   size_t completed) {
    uint64_t rem = remaining > UINT64_MAX ? UINT64_MAX : (uint64_t)remaining;
    uint64_t done = completed > UINT64_MAX ? UINT64_MAX : (uint64_t)completed;
    uint64_t estimate;
    if (done == 0) return UINT64_MAX;
    estimate = elapsed != 0 && rem > UINT64_MAX / elapsed
                   ? UINT64_MAX
                   : elapsed * rem;
    return estimate / done;
}

static inline __attribute__((unused)) void
faber_host_lane_report_fault(const faber_host_lane_fault *fault) {
    faber_trap_owned(fault->message, fault->exit_class);
}

/* Execute an admitted host loop in-place. The checkpoint, saturating estimate,
 * grain and max-4x-worker decision mirror radix-runtime-contract/host_chunks.rs.
 * Sequential prefix chunks run on the caller; any dispatched chunks use the
 * shared pool executor. No write log or publication phase is involved. */
static inline __attribute__((unused)) void
faber_host_lane_launch(size_t lanes, unsigned int workers,
                       size_t min_parallel_lanes, void *context,
                       faber_arena *root_arena, faber_host_lane_chunk chunk) {
    const uint64_t grain = UINT64_C(20000);
    size_t completed = 0;
    size_t checkpoint;
    size_t worker_limit = workers == 0 ? 1 : (size_t)workers;
    uint64_t started;
    faber_host_lane_work work;
    if (chunk == NULL) faber_trap("host lane launch without a chunk callback");
    if (lanes == 0) return;
    work.context = context;
    work.chunk = chunk;
    work.offset = 0;
#ifdef FABER_LANE_TEST_EXACT_CHUNKS
    {
        size_t forced = (size_t)FABER_LANE_TEST_EXACT_CHUNKS;
        faber_host_lane_fault *faults = calloc(forced, sizeof *faults);
        if (faults == NULL) faber_trap("out of memory");
        work.faults = faults;
        if (faber_lane_pool_run_chunks(lanes, forced, workers, &work, root_arena,
                                       faber_host_lane_pool_body) != 0) {
            for (size_t i = 0; i < forced && i < lanes; i++) free(faults[i].message);
            free(faults);
            faber_trap("lane launch worker creation failed");
        }
        for (size_t i = 0; i < forced && i < lanes; i++) {
            if (faults[i].trapped) {
                faber_host_lane_fault saved = faults[i];
                for (size_t j = 0; j < forced && j < lanes; j++)
                    if (j != i) free(faults[j].message);
                free(faults);
                faber_host_lane_report_fault(&saved);
            }
        }
        free(faults);
        return;
    }
#endif
    checkpoint = min_parallel_lanes > 64 ? min_parallel_lanes : 64;
    if (checkpoint > lanes) checkpoint = lanes;
    started = faber_host_lane_now_ns();
    for (;;) {
        size_t next = checkpoint > completed ? checkpoint : completed + 1;
        faber_host_lane_fault fault = {0};
        work.offset = 0;
        work.faults = &fault;
        faber_host_lane_invoke(&work, NULL, 0, completed, next);
        if (fault.trapped) faber_host_lane_report_fault(&fault);
        completed = next;
        if (completed == lanes) return;
        if (worker_limit > 1) {
            size_t remaining = lanes - completed;
            uint64_t now = faber_host_lane_now_ns();
            uint64_t elapsed = now >= started ? now - started : 0;
            uint64_t estimated = faber_host_lane_remaining_estimate(elapsed, remaining, completed);
            uint64_t cap = worker_limit > UINT64_MAX / 4 ? UINT64_MAX : (uint64_t)worker_limit * 4;
            uint64_t chunks = cap;
            uint64_t remaining64 = remaining > UINT64_MAX ? UINT64_MAX : (uint64_t)remaining;
            uint64_t worthwhile = estimated / grain;
            if (chunks > remaining64) chunks = remaining64;
            if (chunks > worthwhile) chunks = worthwhile;
            if (chunks >= 2) {
#ifdef FABER_LANE_TEST_EXACT_CHUNKS
                chunks = (uint64_t)FABER_LANE_TEST_EXACT_CHUNKS;
#endif
                work.offset = completed;
                work.faults = calloc((size_t)chunks, sizeof *work.faults);
                if (work.faults == NULL) faber_trap("out of memory");
                if (faber_lane_pool_run_chunks(remaining, (size_t)chunks, workers,
                                               &work, root_arena,
                                               faber_host_lane_pool_body) != 0) {
                    for (size_t i = 0; i < (size_t)chunks; i++) free(work.faults[i].message);
                    free(work.faults);
                    faber_trap("lane launch worker creation failed");
                }
                faber_host_lane_fault first = {0};
                for (size_t i = 0; i < (size_t)chunks; i++) {
                    faber_host_lane_fault *candidate = &work.faults[i];
                    if (candidate->trapped &&
                        (!first.trapped || candidate->lane < first.lane)) first = *candidate;
                }
                for (size_t i = 0; i < (size_t)chunks; i++)
                    if (work.faults[i].message != first.message) free(work.faults[i].message);
                free(work.faults);
                if (first.trapped) faber_host_lane_report_fault(&first);
                return;
            }
        }
        if (checkpoint > SIZE_MAX / 2) checkpoint = lanes;
        else checkpoint *= 2;
        if (checkpoint <= completed) checkpoint = completed + 1;
        if (checkpoint > lanes) checkpoint = lanes;
    }
}

/* Byte interval of one element write, used only by the overlap check. */
typedef struct faber_lane_interval {
    uint32_t buffer;
    size_t start;
    size_t end;
    size_t chunk;
} faber_lane_interval;

/* One kernel launch's per-chunk state: the generated chunk callback, one log
 * and fault report per chunk, indexed by chunk number. */
typedef struct faber_lane_launch_work {
    void *context;
    faber_lane_chunk chunk;
    size_t count;
    faber_lane_log *logs;
    size_t *fault_lanes;
    void **fault_errors;
    int *faults;
} faber_lane_launch_work;

/* Merge order: (buffer, chunk, start, end). */
static inline __attribute__((unused)) int
faber_lane_chunk_compare(const void *left, const void *right) {
    const faber_lane_interval *a = left;
    const faber_lane_interval *b = right;
    if (a->buffer != b->buffer) return a->buffer < b->buffer ? -1 : 1;
    if (a->chunk != b->chunk) return a->chunk < b->chunk ? -1 : 1;
    if (a->start != b->start) return a->start < b->start ? -1 : 1;
    if (a->end != b->end) return a->end < b->end ? -1 : 1;
    return 0;
}

/* Scan order: (buffer, start, end, chunk), the Rust `sort_unstable` tuple. */
static inline __attribute__((unused)) int
faber_lane_range_compare(const void *left, const void *right) {
    const faber_lane_interval *a = left;
    const faber_lane_interval *b = right;
    if (a->buffer != b->buffer) return a->buffer < b->buffer ? -1 : 1;
    if (a->start != b->start) return a->start < b->start ? -1 : 1;
    if (a->end != b->end) return a->end < b->end ? -1 : 1;
    if (a->chunk != b->chunk) return a->chunk < b->chunk ? -1 : 1;
    return 0;
}

static inline __attribute__((unused)) size_t
faber_lane_write_start(const faber_lane_write *write) {
    if (write->index > SIZE_MAX / write->size) {
        faber_trap("lane write offset overflow");
    }
    return write->index * write->size;
}

/* Find the first cross-chunk overlap in (buffer, start) order, merging each
 * chunk's own intervals: same-chunk overlap is explicitly permitted. Returns
 * true and fills the report when two distinct chunks write the same bytes. */
static inline __attribute__((unused)) int
faber_lane_find_overlap(const faber_lane_launch_work *work, uint32_t *buffer,
                        size_t *start, size_t *end, size_t *first,
                        size_t *second) {
    faber_lane_interval *intervals;
    size_t total = 0;
    size_t kept = 0;
    size_t chunk;
    size_t index;
    size_t reach = SIZE_MAX;
    uint32_t previous_buffer = 0;
    size_t previous_end = 0;
    int ordered = 1;
    int have_previous = 0;
    for (chunk = 0; chunk < work->count; chunk++) {
        const faber_lane_log *log = &work->logs[chunk];
        for (index = 0; index < log->length; index++) {
            const faber_lane_write *write = &log->writes[index];
            size_t begin;
            if (write->size == 0) continue;
            total++;
            if (!ordered) continue;
            begin = faber_lane_write_start(write);
            if (have_previous && (write->buffer < previous_buffer ||
                (write->buffer == previous_buffer && begin < previous_end))) {
                ordered = 0;
                continue;
            }
            previous_buffer = write->buffer;
            previous_end = begin > SIZE_MAX - write->size ? SIZE_MAX : begin + write->size;
            have_previous = 1;
        }
    }
    /* Monotone, disjoint byte ranges cannot overlap across chunks. */
    if (ordered) return 0;
    intervals = malloc(total * sizeof *intervals);
    if (intervals == NULL) faber_trap("out of memory");
    total = 0;
    for (chunk = 0; chunk < work->count; chunk++) {
        const faber_lane_log *log = &work->logs[chunk];
        for (index = 0; index < log->length; index++) {
            const faber_lane_write *write = &log->writes[index];
            size_t begin;
            if (write->size == 0) continue;
            begin = faber_lane_write_start(write);
            intervals[total].buffer = write->buffer;
            intervals[total].start = begin;
            intervals[total].end =
                begin > SIZE_MAX - write->size ? SIZE_MAX : begin + write->size;
            intervals[total].chunk = chunk;
            total++;
        }
    }
    qsort(intervals, total, sizeof *intervals, faber_lane_chunk_compare);
    for (index = 0; index < total; index++) {
        faber_lane_interval current = intervals[index];
        if (kept != 0) {
            faber_lane_interval *last = &intervals[kept - 1];
            if (last->buffer == current.buffer && last->chunk == current.chunk &&
                current.start <= last->end) {
                if (current.end > last->end) last->end = current.end;
                continue;
            }
        }
        intervals[kept] = current;
        kept++;
    }
    qsort(intervals, kept, sizeof *intervals, faber_lane_range_compare);
    for (index = 0; index < kept; index++) {
        const faber_lane_interval *current = &intervals[index];
        if (reach != SIZE_MAX && intervals[reach].buffer == current->buffer) {
            const faber_lane_interval *held = &intervals[reach];
            if (current->start < held->end && held->chunk != current->chunk) {
                *buffer = current->buffer;
                *start = current->start;
                *end = current->end < held->end ? current->end : held->end;
                *first = held->chunk;
                *second = current->chunk;
                free(intervals);
                return 1;
            }
            if (current->end > held->end) reach = index;
        } else {
            reach = index;
        }
    }
    free(intervals);
    return 0;
}

/* Publish chunks 0..=upto in chunk order, each log in write order, so the
 * outcome does not depend on which thread ran which chunk. */
static inline __attribute__((unused)) void
faber_lane_launch_publish(const faber_lane_launch_work *work, size_t upto,
                          void **buffers, size_t buffer_count) {
    size_t chunk;
    for (chunk = 0; chunk <= upto; chunk++) {
        const faber_lane_log *log = &work->logs[chunk];
        size_t index;
        for (index = 0; index < log->length; index++) {
            const faber_lane_write *write = &log->writes[index];
            size_t begin;
            if (write->size == 0) continue;
            if ((size_t)write->buffer >= buffer_count) {
                faber_trap("lane write names a buffer outside the launch table");
            }
            begin = faber_lane_write_start(write);
            memcpy((unsigned char *)buffers[write->buffer] + begin, write->bytes,
                   write->size);
        }
    }
}

static inline __attribute__((unused)) void
faber_lane_launch_release(faber_lane_launch_work *work) {
    size_t chunk;
    if (work->logs != NULL) {
        for (chunk = 0; chunk < work->count; chunk++) free(work->logs[chunk].writes);
    }
    free(work->logs);
    free(work->fault_lanes);
    free(work->fault_errors);
    free(work->faults);
}

/* The kernel launch's pool body: run chunk `chunk`'s callback against its own
 * log on the executing worker's arena and record its fault report. */
static inline __attribute__((unused)) void
faber_lane_launch_body(void *opaque, faber_arena *arena, size_t chunk, size_t lo,
                       size_t hi) {
    faber_lane_launch_work *work = opaque;
    work->faults[chunk] = work->chunk(work->context, arena, lo, hi,
                                      &work->logs[chunk],
                                      &work->fault_lanes[chunk],
                                      &work->fault_errors[chunk]);
}

typedef struct faber_lane_launch_tail {
    faber_lane_launch_work *work;
    size_t chunk_offset;
    size_t lane_offset;
} faber_lane_launch_tail;

static inline __attribute__((unused)) void
faber_lane_launch_tail_body(void *opaque, faber_arena *arena, size_t chunk,
                            size_t lo, size_t hi) {
    faber_lane_launch_tail *tail = opaque;
    faber_lane_launch_body(tail->work, arena, chunk + tail->chunk_offset,
                           lo + tail->lane_offset, hi + tail->lane_offset);
}

/* Run the standard balanced chunks, probing launches inline before
 * dispatching any expensive remainder through the launch-scoped pool.
 * Two-lane launches retain pool dispatch for callbacks that synchronize
 * across both chunks. The probe never publishes writes early.
 *
 * `root_arena` receives the worker arenas' chunks after every worker has joined;
 * it may be NULL only when callbacks do not allocate. `buffers` holds one
 * destination data pointer per buffer identity used by the logs. Returns 0 after
 * publishing every chunk. Returns nonzero after a chunk
 * fault: chunks 0..=f are published in order, later chunks are dropped, and
 * *fault_lane / *fault_error carry the first faulting chunk's report. A
 * cross-chunk overlap publishes nothing and traps with the independence text.
 *
 * # Panics
 * Traps when the worker pool cannot be created, a worker cannot be joined, or
 * a log allocation fails. */
static inline __attribute__((unused)) int
faber_lane_launch(size_t lanes, unsigned int workers, void *context,
                  faber_arena *root_arena, faber_lane_chunk chunk, void **buffers,
                  size_t buffer_count, size_t *fault_lane, void **fault_error) {
    faber_lane_launch_work work;
    size_t index;
    size_t faulted = SIZE_MAX;
    uint32_t buffer;
    size_t start;
    size_t end;
    size_t first;
    size_t second;
    if (chunk == NULL) faber_trap("lane launch without a chunk callback");
    work.context = context;
    work.chunk = chunk;
    work.count = faber_lane_chunk_count(lanes, workers == 0 ? 1 : (size_t)workers);
    if (work.count == 0) {
        *fault_lane = 0;
        *fault_error = NULL;
        return 0;
    }
    work.logs = calloc(work.count, sizeof *work.logs);
    work.fault_lanes = calloc(work.count, sizeof *work.fault_lanes);
    work.fault_errors = calloc(work.count, sizeof *work.fault_errors);
    work.faults = calloc(work.count, sizeof *work.faults);
    if (work.logs == NULL || work.fault_lanes == NULL ||
        work.fault_errors == NULL || work.faults == NULL) {
        faber_lane_launch_release(&work);
        faber_trap("out of memory");
    }
    if (lanes > 2 && workers > 1) {
        size_t completed = 0;
        size_t done_chunks = 0;
        uint64_t started = faber_host_lane_now_ns();
        faber_arena arena = {0};
        while (done_chunks < work.count) {
            size_t lo, hi;
            uint64_t now, elapsed;
            (void)faber_lane_chunk_range(lanes, workers, done_chunks, &lo, &hi);
            faber_lane_launch_body(&work, &arena, done_chunks, lo, hi);
            completed = hi;
            done_chunks++;
            if (done_chunks == work.count) break;
            now = faber_host_lane_now_ns();
            elapsed = now >= started ? now - started : 0;
            if (started == 0 || now == 0 || now < started ||
                faber_host_lane_remaining_estimate(elapsed, lanes - completed,
                                                    completed) >= UINT64_C(40000))
                break;
        }
        if (root_arena != NULL) faber_arena_splice(root_arena, &arena);
        else if (arena.head != NULL) faber_trap("lane launch allocated without a root arena");
        if (done_chunks < work.count) {
            faber_lane_launch_tail tail = {&work, done_chunks, completed};
            if (faber_lane_pool_run_chunks(lanes - completed, work.count - done_chunks,
                                           workers, &tail, root_arena,
                                           faber_lane_launch_tail_body) != 0) {
                faber_lane_launch_release(&work);
                faber_trap("lane launch worker creation failed");
            }
        }
    } else if (faber_lane_pool_run(lanes, workers, &work, root_arena,
                                   faber_lane_launch_body) != 0) {
        faber_lane_launch_release(&work);
        faber_trap("lane launch worker creation failed");
    }
    for (index = 0; index < work.count; index++) {
        if (work.faults[index] != 0) {
            faulted = index;
            break;
        }
    }
    if (faulted != SIZE_MAX) {
        *fault_lane = work.fault_lanes[faulted];
        *fault_error = work.fault_errors[faulted];
        faber_lane_launch_publish(&work, faulted, buffers, buffer_count);
        faber_lane_launch_release(&work);
        return 1;
    }
    if (faber_lane_find_overlap(&work, &buffer, &start, &end, &first, &second)) {
        char message[192];
        faber_lane_launch_release(&work);
        (void)snprintf(message, sizeof message,
                       "buffer %" PRIu32 ": chunks %zu and %zu both write bytes "
                       "%zu..%zu (lanes must write disjoint ranges)",
                       buffer, first, second, start, end);
        faber_trap(message);
    }
    faber_lane_launch_publish(&work, work.count - 1, buffers, buffer_count);
    faber_lane_launch_release(&work);
    *fault_lane = 0;
    *fault_error = NULL;
    return 0;
}

#endif
