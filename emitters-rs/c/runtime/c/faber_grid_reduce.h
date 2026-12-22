/* Canonical QK1 grid fold: one worker dispatch evaluates terms and folds each fixed
 * 1,024-lane block left-to-right, then the caller folds partials in block order.
 * No per-lane buffer, second team, shared arena, or worker-dependent arithmetic order.
 * Only read-only, non-failable callbacks are admitted by the emitter.
 *
 * The fold's combine law is a callback, so an exact integer sum (checked addition in
 * the exact carrier) and an ordered extremum (value plus index, ties to the lower
 * index) run through the same dispatch as the float sum and product. A fold with no
 * identity traps on an empty source instead of inventing a value. */
#ifndef FABER_GRID_REDUCE_H
#define FABER_GRID_REDUCE_H
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>

#define FABER_GRID_REDUCE(NAME, TYPE, COMBINE, IDENTITY, EMPTY_TRAPS)                                \
    typedef struct faber_grid_reduce_##NAME##_work {                                                 \
        TYPE (*term)(void *, size_t);                                                                \
        void *context;                                                                               \
        TYPE *partials;                                                                              \
        size_t length;                                                                               \
        size_t blocks;                                                                               \
        atomic_size_t next;                                                                          \
    } faber_grid_reduce_##NAME##_work;                                                               \
    static inline __attribute__((unused)) void *faber_grid_reduce_##NAME##_worker(void *opaque) {    \
        faber_grid_reduce_##NAME##_work *work = opaque;                                              \
        size_t block;                                                                                \
        while ((block = atomic_fetch_add_explicit(&work->next, 1,                                    \
                                                   memory_order_relaxed)) < work->blocks) {          \
            size_t start = block * 1024;                                                             \
            size_t end = start + 1024;                                                               \
            size_t index;                                                                            \
            TYPE value;                                                                              \
            if (end > work->length) end = work->length;                                              \
            value = work->term(work->context, start);                                                \
            for (index = start + 1; index < end; index++) {                                          \
                value = COMBINE(value, work->term(work->context, index));                            \
            }                                                                                        \
            work->partials[block] = value;                                                           \
        }                                                                                            \
        return NULL;                                                                                 \
    }                                                                                                \
    static inline __attribute__((unused)) TYPE faber_grid_reduce_##NAME(                             \
        TYPE (*term)(void *, size_t), void *context, int64_t length, unsigned int requested_workers) { \
        size_t count;                                                                                \
        size_t blocks;                                                                               \
        size_t worker_count;                                                                         \
        size_t created = 0;                                                                          \
        size_t index;                                                                                \
        TYPE result;                                                                                 \
        bool first = true;                                                                           \
        TYPE *partials;                                                                              \
        pthread_t *threads;                                                                          \
        faber_grid_reduce_##NAME##_work work;                                                        \
        if (length < 0 || term == NULL) {                                                            \
            faber_trap("grid reduction invalid term callback");                                      \
        }                                                                                            \
        if (length == 0) {                                                                           \
            if (EMPTY_TRAPS) faber_trap("grid reduction over no elements");                          \
            return IDENTITY;                                                                         \
        }                                                                                            \
        count = (size_t)length;                                                                      \
        blocks = count / 1024 + (count % 1024 != 0);                                                 \
        if (blocks > SIZE_MAX / sizeof(TYPE)) faber_trap("out of memory");                           \
        partials = malloc(blocks * sizeof(TYPE));                                                    \
        if (partials == NULL) faber_trap("out of memory");                                           \
        worker_count = requested_workers == 0 ? 1 : (size_t)requested_workers;                       \
        if (worker_count > blocks) worker_count = blocks;                                            \
        threads = worker_count > 1 ? malloc((worker_count - 1) * sizeof(pthread_t)) : NULL;          \
        if (worker_count > 1 && threads == NULL) {                                                   \
            free(partials);                                                                          \
            faber_trap("out of memory");                                                             \
        }                                                                                            \
        work.term = term;                                                                            \
        work.context = context;                                                                      \
        work.partials = partials;                                                                    \
        work.length = count;                                                                         \
        work.blocks = blocks;                                                                        \
        atomic_init(&work.next, 0);                                                                  \
        for (index = 0; index + 1 < worker_count; index++) {                                         \
            if (pthread_create(&threads[index], NULL,                                                \
                               faber_grid_reduce_##NAME##_worker, &work) != 0) {                     \
                break;                                                                               \
            }                                                                                        \
            created++;                                                                               \
        }                                                                                            \
        if (created + 1 != worker_count) {                                                           \
            for (index = 0; index < created; index++) {                                              \
                if (pthread_join(threads[index], NULL) != 0) {                                       \
                    faber_trap("grid reduction worker join failed");                                 \
                }                                                                                    \
            }                                                                                        \
            free(threads);                                                                           \
            free(partials);                                                                          \
            faber_trap("grid reduction worker creation failed");                                     \
        }                                                                                            \
        (void)faber_grid_reduce_##NAME##_worker(&work);                                              \
        for (index = 0; index < created; index++) {                                                  \
            if (pthread_join(threads[index], NULL) != 0) {                                           \
                free(threads);                                                                       \
                free(partials);                                                                      \
                faber_trap("grid reduction worker join failed");                                     \
            }                                                                                        \
        }                                                                                            \
        free(threads);                                                                               \
        result = IDENTITY;                                                                           \
        for (index = 0; index < blocks; index++) {                                                   \
            result = first ? partials[index] : COMBINE(result, partials[index]);                     \
            first = false;                                                                           \
        }                                                                                            \
        free(partials);                                                                              \
        return result;                                                                               \
    }

static inline __attribute__((unused)) float faber_grid_add_f32(float a, float b) { return a + b; }
static inline __attribute__((unused)) float faber_grid_mul_f32(float a, float b) { return a * b; }
static inline __attribute__((unused)) double faber_grid_add_f64(double a, double b) { return a + b; }
static inline __attribute__((unused)) double faber_grid_mul_f64(double a, double b) { return a * b; }

FABER_GRID_REDUCE(f32_sum, float, faber_grid_add_f32, 0.0f, false)
FABER_GRID_REDUCE(f32_product, float, faber_grid_mul_f32, 1.0f, false)
FABER_GRID_REDUCE(f64_sum, double, faber_grid_add_f64, 0.0, false)
FABER_GRID_REDUCE(f64_product, double, faber_grid_mul_f64, 1.0, false)
FABER_GRID_REDUCE(exact_sum, faber_i128, faber_add, INT64_C(0), false)

#endif
