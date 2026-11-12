/*
 * Canonical host implementation for emitted C grid reductions.
 *
 * Terms are produced in source row-major order by the generated kernel wrapper. This helper folds
 * every fixed 1,024-lane block independently (blocks may run on pthread workers), then combines
 * the partials from low to high block index. Worker scheduling therefore cannot change arithmetic
 * order. The requested worker count is supplied by the generated program's --threads policy.
 */
#ifndef FABER_GRID_REDUCE_H
#define FABER_GRID_REDUCE_H

#include <pthread.h>
#include <stdatomic.h>

typedef void (*faber_grid_term_callback)(void *, size_t);
typedef struct faber_grid_parallel_work {
    size_t length;
    size_t chunks;
    atomic_size_t next;
    faber_grid_term_callback callback;
    void *context;
} faber_grid_parallel_work;

static inline __attribute__((unused)) void *faber_grid_parallel_worker(void *opaque) {
    faber_grid_parallel_work *work = opaque;
    size_t chunk;
    while ((chunk = atomic_fetch_add_explicit(&work->next, 1, memory_order_relaxed)) < work->chunks) {
        size_t base = work->length / work->chunks;
        size_t extra = work->length % work->chunks;
        size_t start = chunk * base + (chunk < extra ? chunk : extra);
        size_t end = start + base + (chunk < extra ? 1 : 0);
        size_t index;
        for (index = start; index < end; index++) work->callback(work->context, index);
    }
    return NULL;
}

static inline __attribute__((unused)) void faber_grid_parallel(
    size_t length, unsigned int requested_workers, faber_grid_term_callback callback, void *context) {
    size_t workers = requested_workers == 0 ? 1 : (size_t)requested_workers;
    size_t chunks;
    size_t created = 0;
    size_t index;
    pthread_t *threads;
    faber_grid_parallel_work work;
    if (length == 0) return;
    chunks = workers > SIZE_MAX / 4 ? length : workers * 4;
    if (chunks > length) chunks = length;
    if (workers > chunks) workers = chunks;
    threads = workers > 1 ? malloc((workers - 1) * sizeof(pthread_t)) : NULL;
    if (workers > 1 && threads == NULL) faber_trap("out of memory");
    work.length = length;
    work.chunks = chunks;
    work.callback = callback;
    work.context = context;
    atomic_init(&work.next, 0);
    for (index = 0; index + 1 < workers; index++) {
        if (pthread_create(&threads[index], NULL, faber_grid_parallel_worker, &work) != 0) break;
        created++;
    }
    (void)faber_grid_parallel_worker(&work);
    for (index = 0; index < created; index++) {
        if (pthread_join(threads[index], NULL) != 0) {
            free(threads);
            faber_trap("grid reduction worker join failed");
        }
    }
    free(threads);
}


#define FABER_GRID_REDUCE(NAME, TYPE)                                                \
    typedef struct faber_grid_reduce_##NAME##_work {                                 \
        const TYPE *terms;                                                           \
        TYPE *partials;                                                              \
        size_t length;                                                               \
        size_t blocks;                                                               \
        atomic_size_t next;                                                          \
        bool product;                                                                \
    } faber_grid_reduce_##NAME##_work;                                               \
    static inline __attribute__((unused)) void *faber_grid_reduce_##NAME##_worker(void *opaque) {            \
        faber_grid_reduce_##NAME##_work *work = opaque;                              \
        size_t block;                                                                \
        while ((block = atomic_fetch_add_explicit(&work->next, 1,                     \
                                                   memory_order_relaxed)) < work->blocks) { \
            size_t start = block * 1024;                                              \
            size_t end = start + 1024;                                               \
            size_t index;                                                            \
            TYPE value;                                                              \
            if (end > work->length) end = work->length;                              \
            value = work->terms[start];                                               \
            for (index = start + 1; index < end; index++) {                           \
                value = work->product ? (TYPE)(value * work->terms[index])           \
                                      : (TYPE)(value + work->terms[index]);          \
            }                                                                         \
            work->partials[block] = value;                                            \
        }                                                                             \
        return NULL;                                                                  \
    }                                                                                 \
    static inline __attribute__((unused)) TYPE faber_grid_reduce_##NAME(                                     \
        const TYPE *terms, int64_t length, bool product, unsigned int requested_workers) { \
        size_t count;                                                                \
        size_t blocks;                                                               \
        size_t worker_count;                                                         \
        size_t created = 0;                                                          \
        size_t index;                                                                \
        TYPE result;                                                                 \
        bool first = true;                                                           \
        TYPE *partials;                                                              \
        pthread_t *threads;                                                          \
        faber_grid_reduce_##NAME##_work work;                                        \
        if (length < 0 || (length > 0 && terms == NULL)) {                            \
            faber_trap("grid reduction invalid term buffer");                       \
        }                                                                             \
        if (length == 0) return product ? (TYPE)1.0 : (TYPE)0.0;                      \
        count = (size_t)length;                                                       \
        blocks = count / 1024 + (count % 1024 != 0);                                  \
        if (blocks > SIZE_MAX / sizeof(TYPE)) faber_trap("out of memory");            \
        partials = malloc(blocks * sizeof(TYPE));                                    \
        if (partials == NULL) faber_trap("out of memory");                           \
        worker_count = requested_workers == 0 ? 1 : (size_t)requested_workers;        \
        if (worker_count > blocks) worker_count = blocks;                             \
        threads = worker_count > 1 ? malloc((worker_count - 1) * sizeof(pthread_t)) : NULL; \
        if (worker_count > 1 && threads == NULL) {                                    \
            free(partials);                                                          \
            faber_trap("out of memory");                                             \
        }                                                                             \
        work.terms = terms;                                                          \
        work.partials = partials;                                                    \
        work.length = count;                                                         \
        work.blocks = blocks;                                                        \
        work.product = product;                                                      \
        atomic_init(&work.next, 0);                                                   \
        for (index = 0; index + 1 < worker_count; index++) {                          \
            if (pthread_create(&threads[index], NULL,                                 \
                               faber_grid_reduce_##NAME##_worker, &work) != 0) {      \
                break;                                                               \
            }                                                                         \
            created++;                                                               \
        }                                                                             \
        (void)faber_grid_reduce_##NAME##_worker(&work);                               \
        for (index = 0; index < created; index++) {                                   \
            if (pthread_join(threads[index], NULL) != 0) {                            \
                free(threads);                                                       \
                free(partials);                                                      \
                faber_trap("grid reduction worker join failed");                    \
            }                                                                         \
        }                                                                             \
        free(threads);                                                               \
        result = product ? (TYPE)1.0 : (TYPE)0.0;                                    \
        for (index = 0; index < blocks; index++) {                                    \
            result = first ? partials[index]                                         \
                           : (product ? (TYPE)(result * partials[index])             \
                                      : (TYPE)(result + partials[index]));           \
            first = false;                                                          \
        }                                                                             \
        free(partials);                                                              \
        return result;                                                               \
    }

FABER_GRID_REDUCE(f32, float)
FABER_GRID_REDUCE(f64, double)

#undef FABER_GRID_REDUCE

#endif
